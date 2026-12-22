use futures::future::{Either, select};
use std::pin::pin;
use std::time::Duration;

use tokio::sync::{mpsc, watch};

use crate::client::{apply_timeout, infer_request};
use crate::generated::inference::grpc_inference_service_client::GrpcInferenceServiceClient;
use crate::generated::inference::{ModelInferRequest, ModelStreamInferResponse};
use crate::{Error, InferInput, InferOptions, InferResponse, Result, TritonClient};

/// Options of one bidirectional inference RPC, owned by that RPC after opening.
/// The queue bounds request count, not bytes or requests already accepted by Triton.
///
/// # Examples
///
/// ```ignore
/// let options = InferStreamOptions {
///     queue_capacity: 8,
///     timeout: Some(std::time::Duration::from_secs(60)),
/// };
/// let (sender, mut receiver) = client.open_infer_stream(options)?;
/// ```
#[derive(Debug, Clone)]
pub struct InferStreamOptions {
    /// Maximum number of requests waiting locally for the gRPC transport.
    /// Must be positive and no larger than Tokio's semaphore permit limit.
    pub queue_capacity: usize,
    /// Deadline of the whole RPC, including opening, sending and reading.
    /// `None` leaves the RPC without a deadline.
    pub timeout: Option<Duration>,
}

impl Default for InferStreamOptions {
    fn default() -> Self {
        Self {
            queue_capacity: 32,
            timeout: None,
        }
    }
}

/// One response or request-level error received on a bidirectional RPC.
/// A request error does not itself close the RPC. Terminal transport errors are
/// returned separately as [`Error::Grpc`] by [`InferStreamReceiver::next`].
///
/// # Examples
///
/// ```ignore
/// match receiver.next().await.transpose()? {
///     Some(InferStreamResponse::Response(response)) => println!("{}", response.id),
///     Some(InferStreamResponse::RequestError { id, message }) => println!("{id:?}: {message}"),
///     None => (),
/// }
/// ```
#[derive(Debug, Clone, PartialEq)]
pub enum InferStreamResponse {
    /// A response, including empty final responses and their parameters.
    Response(InferResponse),
    /// Triton reported a failure of an individual inference request.
    RequestError {
        /// The request ID, when Triton included response metadata with the error.
        id: Option<String>,
        /// The inference error message supplied by Triton.
        message: String,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Control {
    Open,
    Closing,
    Cancelled,
    Ended,
}

/// Cloneable sending side of one inference RPC. Clones share a bounded queue.
/// Dropping the last sender closes the input after queued requests are sent.
/// Dropping a single clone does not close the input. The receiver owns the RPC's
/// lifetime: dropping it cancels the RPC even while senders remain.
///
/// # Examples
///
/// ```ignore
/// sender.send("model", None, [input], ["OUTPUT"], InferOptions::default()).await?;
/// sender.close();
/// ```
#[derive(Clone)]
pub struct InferStreamSender {
    requests: mpsc::Sender<ModelInferRequest>,
    control: watch::Sender<Control>,
}

impl InferStreamSender {
    /// Waits for queue capacity and enqueues a request. Success does not mean
    /// Triton accepted or finished it. IDs and sequence parameters belong to the
    /// caller; responses of different requests may interleave.
    ///
    /// Fails if the input is closed or cancelled, or `options.timeout` is set:
    /// per-request deadlines are not supported here. Set the RPC deadline in
    /// [`InferStreamOptions`], or Triton's queue timeout through request parameters.
    /// Cancelling this future before it returns does not enqueue the request.
    ///
    /// # Examples
    ///
    /// ```ignore
    /// let options = InferOptions { id: Some("chunk-1".into()), ..Default::default() };
    /// sender.send("asr", None, [audio], ["TEXT"], options).await?;
    /// ```
    pub async fn send(
        &self,
        model: &str,
        version: Option<&str>,
        inputs: impl IntoIterator<Item = InferInput>,
        output_names: impl IntoIterator<Item = impl AsRef<str>>,
        options: InferOptions,
    ) -> Result<()> {
        if options.timeout.is_some() {
            return Err(Error::InvalidArgument(
                "set the RPC timeout in InferStreamOptions; InferOptions.timeout is not supported by send".into(),
            ));
        }
        let mut control = self.control.subscribe();
        if *control.borrow() != Control::Open {
            return Err(Error::StreamClosed);
        }
        let permit = match select(pin!(control.changed()), pin!(self.requests.reserve())).await {
            Either::Left(_) => return Err(Error::StreamClosed),
            Either::Right((permit, _)) => permit.map_err(|_| Error::StreamClosed)?,
        };
        let request = infer_request(model, version, inputs, output_names, options);
        // Serialize enqueueing with global close: an outstanding permit must not
        // insert a new request after another clone has closed the input.
        let state = control.borrow();
        if *state != Control::Open {
            return Err(Error::StreamClosed);
        }
        permit.send(request);
        Ok(())
    }

    /// Closes the input for every sender clone. Queued requests are drained;
    /// responses remain readable until Triton finishes the RPC. Does not wait.
    /// Blocked and future sends fail with [`Error::StreamClosed`].
    ///
    /// # Examples
    ///
    /// ```ignore
    /// sender.close();
    /// while let Some(response) = receiver.next().await { println!("{:?}", response?); }
    /// ```
    pub fn close(&self) {
        self.control.send_if_modified(|state| {
            if *state == Control::Open {
                *state = Control::Closing;
                true
            } else {
                false
            }
        });
    }

    /// Cancels the whole RPC, including requests sent by other sender clones.
    /// Unsent requests are discarded. Already running server work may complete;
    /// backend code must observe cancellation. Buffered responses may still arrive
    /// before the receiver's terminal CANCELLED error.
    ///
    /// # Examples
    ///
    /// ```ignore
    /// sender.cancel();
    /// ```
    pub fn cancel(&self) {
        cancel(&self.control);
    }
}

/// Receiving side of one RPC. Reads responses in transport order without
/// dispatching them by request ID. Dropping it cancels the RPC and closes all
/// senders. A bounded response queue propagates slow reads to the transport.
///
/// # Examples
///
/// ```ignore
/// while let Some(item) = receiver.next().await {
///     println!("{:?}", item?);
/// }
/// ```
pub struct InferStreamReceiver {
    responses: mpsc::Receiver<Result<InferStreamResponse>>,
    control: watch::Sender<Control>,
}

impl InferStreamReceiver {
    /// Reads the next response or request-level error. `None` means the whole
    /// RPC has ended, not merely one inference request. An outer error is terminal;
    /// the following call returns `None`. Empty final responses remain visible.
    /// Cancelling this future does not consume a response.
    ///
    /// # Examples
    ///
    /// ```ignore
    /// if let Some(item) = receiver.next().await { println!("{:?}", item?); }
    /// ```
    pub async fn next(&mut self) -> Option<Result<InferStreamResponse>> {
        self.responses.recv().await
    }

    /// Cancels this RPC, including every sender clone. Does not wait for server
    /// work to stop; buffered responses may precede the terminal CANCELLED error.
    ///
    /// # Examples
    ///
    /// ```ignore
    /// receiver.cancel();
    /// ```
    pub fn cancel(&self) {
        cancel(&self.control);
    }
}

impl Drop for InferStreamReceiver {
    fn drop(&mut self) {
        cancel(&self.control);
    }
}

impl TritonClient {
    /// Starts one bidirectional inference RPC with independent sending and reading.
    /// Requires a Tokio runtime. Connection errors are delivered by the receiver;
    /// opening does not wait for server response headers, which may require the
    /// first inference to finish. Returns an error for an invalid queue capacity,
    /// an unrepresentable deadline, or a missing Tokio runtime.
    ///
    /// The RPC can carry requests for different models and sequences. Closing its
    /// input drains queued requests; dropping its receiver cancels the whole RPC.
    /// There is no reconnect, retry, ID allocation or response dispatch. A response
    /// with `triton_final_response=true` finishes one request, not the RPC.
    ///
    /// # Examples
    ///
    /// ```ignore
    /// let (sender, mut receiver) = client.open_infer_stream(InferStreamOptions::default())?;
    /// let producer = tokio::spawn(async move {
    ///     sender.send("model", None, [first], ["OUTPUT"], InferOptions::default()).await?;
    ///     sender.send("model", None, [second], ["OUTPUT"], InferOptions::default()).await?;
    ///     sender.close();
    ///     Ok::<_, triton_ng_client::Error>(())
    /// });
    /// while let Some(response) = receiver.next().await { println!("{:?}", response?); }
    /// producer.await??;
    /// ```
    pub fn open_infer_stream(
        &self,
        options: InferStreamOptions,
    ) -> Result<(InferStreamSender, InferStreamReceiver)> {
        validate_capacity(options.queue_capacity)?;
        let runtime = tokio::runtime::Handle::try_current().map_err(|error| {
            Error::InvalidArgument(format!("a Tokio runtime is required: {error}"))
        })?;
        let deadline = options
            .timeout
            .map(|timeout| {
                tokio::time::Instant::now()
                    .checked_add(timeout)
                    .ok_or_else(|| Error::InvalidArgument("RPC deadline overflows Instant".into()))
            })
            .transpose()?;
        let (requests, input) = mpsc::channel(options.queue_capacity);
        let (responses, output) = mpsc::channel(1);
        let (control, _) = watch::channel(Control::Open);
        let incoming = request_stream(input, control.subscribe());
        let client = self.grpc_client();
        let task_control = control.clone();
        runtime.spawn(async move {
            let mut cancelled = task_control.subscribe();
            let outcome = {
                let forward = forward(client, incoming, options.timeout, &responses);
                let deadline = pin!(wait_deadline(deadline));
                let forward = pin!(forward);
                let work = select(deadline, forward);
                match select(pin!(wait_cancelled(&mut cancelled)), pin!(work)).await {
                    Either::Left(_) => Err(Error::Grpc(tonic::Status::cancelled(
                        "inference stream cancelled",
                    ))),
                    Either::Right((Either::Left(_), _)) => Err(Error::Grpc(
                        tonic::Status::deadline_exceeded("inference stream deadline exceeded"),
                    )),
                    Either::Right((Either::Right((result, _)), _)) => result,
                }
            };
            task_control.send_replace(Control::Ended);
            if let Err(error) = outcome {
                // The transport future has already been dropped, so delivering
                // this error cannot postpone cancellation while the reader stalls.
                let _ = responses.send(Err(error)).await;
            }
        });
        Ok((
            InferStreamSender {
                requests,
                control: control.clone(),
            },
            InferStreamReceiver {
                responses: output,
                control,
            },
        ))
    }
}

fn validate_capacity(capacity: usize) -> Result<()> {
    if capacity == 0 || capacity > tokio::sync::Semaphore::MAX_PERMITS {
        return Err(Error::InvalidArgument(
            "queue_capacity must be positive and fit Tokio's semaphore limit".into(),
        ));
    }
    Ok(())
}

fn cancel(control: &watch::Sender<Control>) {
    control.send_if_modified(|state| {
        if *state != Control::Ended && *state != Control::Cancelled {
            *state = Control::Cancelled;
            true
        } else {
            false
        }
    });
}

fn request_stream(
    requests: mpsc::Receiver<ModelInferRequest>,
    control: watch::Receiver<Control>,
) -> impl futures_core::Stream<Item = ModelInferRequest> + Send {
    futures::stream::unfold(
        (requests, control),
        |(mut requests, mut control)| async move {
            loop {
                let state = *control.borrow_and_update();
                match state {
                    Control::Cancelled | Control::Ended => return None,
                    Control::Closing => requests.close(),
                    Control::Open => (),
                }
                if control.has_changed().is_err() {
                    requests.close();
                    return requests
                        .recv()
                        .await
                        .map(|request| (request, (requests, control)));
                }
                let next = {
                    match select(pin!(control.changed()), pin!(requests.recv())).await {
                        Either::Left(_) => continue,
                        Either::Right((request, _)) => request,
                    }
                };
                return next.map(|request| (request, (requests, control)));
            }
        },
    )
}

async fn forward(
    mut client: GrpcInferenceServiceClient<tonic::transport::Channel>,
    requests: impl futures_core::Stream<Item = ModelInferRequest> + Send + 'static,
    timeout: Option<Duration>,
    output: &mpsc::Sender<Result<InferStreamResponse>>,
) -> Result<()> {
    let mut responses = client
        .model_stream_infer(apply_timeout(tonic::Request::new(requests), timeout))
        .await?
        .into_inner();
    while let Some(message) = responses.message().await? {
        let response = decode_response(message)?;
        if output.send(Ok(response)).await.is_err() {
            return Ok(());
        }
    }
    Ok(())
}

fn decode_response(message: ModelStreamInferResponse) -> Result<InferStreamResponse> {
    if !message.error_message.is_empty() {
        return Ok(InferStreamResponse::RequestError {
            id: message
                .infer_response
                .map(|response| response.id)
                .filter(|id| !id.is_empty()),
            message: message.error_message,
        });
    }
    let response = message
        .infer_response
        .ok_or_else(|| Error::Decode("stream response without a response".into()))?;
    Ok(InferStreamResponse::Response(InferResponse::from_proto(
        response,
    )?))
}

async fn wait_cancelled(control: &mut watch::Receiver<Control>) {
    loop {
        if *control.borrow_and_update() == Control::Cancelled {
            return;
        }
        if control.changed().await.is_err() {
            return;
        }
    }
}

async fn wait_deadline(deadline: Option<tokio::time::Instant>) {
    match deadline {
        Some(deadline) if deadline <= tokio::time::Instant::now() => (),
        Some(deadline) => tokio::time::sleep_until(deadline).await,
        None => std::future::pending().await,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Parameter;
    use crate::generated::inference::{
        InferParameter, ModelInferResponse, infer_parameter::ParameterChoice,
    };
    use futures::{FutureExt, StreamExt};
    use std::collections::HashMap;

    #[tokio::test]
    async fn sending_waits_until_queue_capacity_is_available() -> Result<()> {
        let mut sut = Sut::new(1);
        sut.send("first").await?;
        let sender = sut.sender.clone();
        let mut pending = pin!(sender.send("model", None, [], ["OUTPUT"], options("second")));
        let blocked = pending.as_mut().now_or_never().is_none();

        let first = sut.take().await?;
        pending.await?;
        let second = sut.take().await?;

        let actual = (blocked, first, second);
        let expected = (true, "first".to_string(), "second".to_string());
        assert_eq!(actual, expected);
        Ok(())
    }

    #[tokio::test]
    async fn closing_the_input_drains_queued_requests_and_refuses_new_sends() -> Result<()> {
        let sut = Sut::new(2);
        sut.send("first").await?;
        sut.send("second").await?;

        sut.sender.close();
        let refused = matches!(sut.send("third").await, Err(Error::StreamClosed));
        let ids = sut.drain().await;

        let actual = (ids, refused);
        let expected = (vec!["first".to_string(), "second".to_string()], true);
        assert_eq!(actual, expected);
        Ok(())
    }

    #[tokio::test]
    async fn global_close_wakes_sends_waiting_for_capacity() -> Result<()> {
        let sut = Sut::new(1);
        sut.send("first").await?;
        let mut pending = pin!(sut.send("second"));
        let blocked = pending.as_mut().now_or_never().is_none();

        sut.sender.close();
        let refused = matches!(pending.await, Err(Error::StreamClosed));

        let actual = (blocked, refused);
        let expected = (true, true);
        assert_eq!(actual, expected);
        Ok(())
    }

    #[tokio::test]
    async fn dropping_one_sender_clone_keeps_the_input_open() -> Result<()> {
        let mut sut = Sut::new(1);
        let other = sut.sender.clone();

        drop(other);
        sut.send("still-open").await?;
        let actual = sut.take().await?;

        let expected = "still-open";
        assert_eq!(actual, expected);
        Ok(())
    }

    #[tokio::test]
    async fn dropping_the_last_sender_drains_the_input() -> Result<()> {
        let sut = Sut::new(1);
        sut.send("last").await?;
        let Sut { sender, requests } = sut;

        drop(sender);
        let actual: Vec<_> = request_stream(requests, watch::channel(Control::Open).1)
            .map(|request| request.id)
            .collect()
            .await;

        let expected = vec!["last".to_string()];
        assert_eq!(actual, expected);
        Ok(())
    }

    #[tokio::test]
    async fn cancellation_discards_requests_that_have_not_reached_the_transport() -> Result<()> {
        let sut = Sut::new(1);
        sut.send("queued").await?;

        sut.sender.cancel();
        let actual = sut.drain().await;

        let expected: Vec<String> = vec![];
        assert_eq!(actual, expected);
        Ok(())
    }

    #[tokio::test]
    async fn dropping_the_receiver_closes_every_sender_clone() -> Result<()> {
        let sut = Sut::new(1);
        let (_, responses) = mpsc::channel(1);
        let receiver = InferStreamReceiver {
            responses,
            control: sut.sender.control.clone(),
        };
        let other = sut.sender.clone();

        drop(receiver);
        let actual = matches!(
            other
                .send("model", None, [], ["OUTPUT"], InferOptions::default())
                .await,
            Err(Error::StreamClosed)
        );

        let expected = true;
        assert_eq!(actual, expected);
        Ok(())
    }

    #[tokio::test]
    async fn per_request_deadlines_are_rejected_without_enqueueing() -> Result<()> {
        let mut sut = Sut::new(1);
        let options = InferOptions {
            timeout: Some(Duration::from_secs(1)),
            ..Default::default()
        };

        let error = sut
            .sender
            .send("model", None, [], ["OUTPUT"], options)
            .await
            .err()
            .map(|error| error.to_string());
        let queued = sut.requests.try_recv().is_ok();

        let actual = (error, queued);
        let expected = (Some("invalid argument: set the RPC timeout in InferStreamOptions; InferOptions.timeout is not supported by send".to_string()), false);
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn invalid_queue_capacities_return_errors() {
        let actual: Vec<_> = [0, tokio::sync::Semaphore::MAX_PERMITS + 1]
            .into_iter()
            .map(|capacity| {
                validate_capacity(capacity)
                    .err()
                    .map(|error| error.to_string())
            })
            .collect();
        let expected = vec![
            Some(
                "invalid argument: queue_capacity must be positive and fit Tokio's semaphore limit"
                    .to_string()
            );
            2
        ];
        assert_eq!(actual, expected);
    }

    #[test]
    fn empty_final_responses_preserve_request_ids_and_parameters() -> Result<()> {
        let message = ModelStreamInferResponse {
            infer_response: Some(ModelInferResponse {
                id: "finished".into(),
                parameters: HashMap::from([(
                    "triton_final_response".into(),
                    InferParameter {
                        parameter_choice: Some(ParameterChoice::BoolParam(true)),
                    },
                )]),
                ..Default::default()
            }),
            ..Default::default()
        };

        let actual = decode_response(message)?;

        let expected = InferStreamResponse::Response(InferResponse {
            id: "finished".into(),
            outputs: vec![],
            parameters: HashMap::from([("triton_final_response".into(), Parameter::Bool(true))]),
        });
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn inference_errors_preserve_the_request_id_supplied_by_triton() -> Result<()> {
        let message = ModelStreamInferResponse {
            error_message: "invalid input".into(),
            infer_response: Some(ModelInferResponse {
                id: "failed".into(),
                ..Default::default()
            }),
        };

        let actual = decode_response(message)?;

        let expected = InferStreamResponse::RequestError {
            id: Some("failed".into()),
            message: "invalid input".into(),
        };
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn inference_errors_without_response_metadata_remain_request_errors() -> Result<()> {
        let message = ModelStreamInferResponse {
            error_message: "invalid input".into(),
            infer_response: None,
        };

        let actual = decode_response(message)?;

        let expected = InferStreamResponse::RequestError {
            id: None,
            message: "invalid input".into(),
        };
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn responses_without_metadata_are_decode_errors() {
        let actual = decode_response(ModelStreamInferResponse::default())
            .err()
            .map(|error| error.to_string());
        let expected = Some("decode error: stream response without a response".to_string());
        assert_eq!(actual, expected);
    }

    #[tokio::test]
    async fn an_expired_rpc_deadline_is_terminal() -> Result<()> {
        let client = TritonClient::new(
            crate::TritonClientConfig::new("http://127.0.0.1:9").with_lazy_connect(),
        )
        .await?;
        let (_, mut receiver) = client.open_infer_stream(InferStreamOptions {
            queue_capacity: 1,
            timeout: Some(Duration::ZERO),
        })?;

        let code = match receiver.next().await {
            Some(Err(Error::Grpc(status))) => Some(status.code()),
            _ => None,
        };
        let ended = receiver.next().await.is_none();

        let actual = (code, ended);
        let expected = (Some(tonic::Code::DeadlineExceeded), true);
        assert_eq!(actual, expected);
        Ok(())
    }

    struct Sut {
        sender: InferStreamSender,
        requests: mpsc::Receiver<ModelInferRequest>,
    }

    impl Sut {
        fn new(capacity: usize) -> Self {
            let (requests, receiver) = mpsc::channel(capacity);
            let (control, _) = watch::channel(Control::Open);
            Self {
                sender: InferStreamSender { requests, control },
                requests: receiver,
            }
        }
        async fn send(&self, id: &str) -> Result<()> {
            self.sender
                .send("model", None, [], ["OUTPUT"], options(id))
                .await
        }
        async fn take(&mut self) -> Result<String> {
            self.requests
                .recv()
                .await
                .map(|request| request.id)
                .ok_or(Error::StreamClosed)
        }
        async fn drain(self) -> Vec<String> {
            let stream = request_stream(self.requests, self.sender.control.subscribe());
            stream.map(|request| request.id).collect().await
        }
    }

    fn options(id: &str) -> InferOptions {
        InferOptions {
            id: Some(id.to_string()),
            ..Default::default()
        }
    }
}
