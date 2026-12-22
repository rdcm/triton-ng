use super::Sut;
use anyhow::{Context, Result};
use std::collections::{BTreeMap, HashMap};
use std::time::Duration;
use triton_ng_client::{
    InferInput, InferOptions, InferStreamOptions, InferStreamReceiver, InferStreamResponse,
    InferStreamSender, OutputData, Parameter,
};

type Digits = BTreeMap<String, Vec<Option<i32>>>;

impl Sut {
    pub(crate) async fn duplex_roundtrip(&self, first_images: usize) -> Result<Digits> {
        let (sender, mut receiver) = self.duplex(None)?;
        self.send_duplex(&sender, "first", first_images, None)
            .await?;
        let mut digits = BTreeMap::new();
        let first = receiver.next().await.context("missing first response")??;
        record(&mut digits, first)?;
        self.send_duplex(&sender, "second", 1, None).await?;
        sender.close();
        while let Some(response) = receiver.next().await {
            record(&mut digits, response?)?;
        }
        Ok(digits)
    }

    pub(crate) async fn duplex_request_error(&self) -> Result<(bool, Digits)> {
        let (sender, mut receiver) = self.duplex(None)?;
        sender
            .send(
                self.model("no_such_model"),
                None,
                [],
                ["DIGIT"],
                InferOptions {
                    id: Some("bad".into()),
                    ..Default::default()
                },
            )
            .await?;
        let request_error = matches!(
            receiver.next().await.context("missing request error")??,
            InferStreamResponse::RequestError { .. }
        );
        self.send_duplex(&sender, "good", 1, None).await?;
        sender.close();
        let mut digits = BTreeMap::new();
        while let Some(response) = receiver.next().await {
            record(&mut digits, response?)?;
        }
        Ok((request_error, digits))
    }

    pub(crate) async fn duplex_cancel(&self, drop_receiver: bool) -> Result<(bool, bool)> {
        let (_, before) = self.stream_counters().await?;
        let (sender, mut receiver) = self.duplex(None)?;
        self.send_duplex(&sender, "held", 1, Some("hold_until_cancelled"))
            .await?;
        receiver.next().await.context("missing held response")??;
        self.wait_held().await?;
        let cancelled = if drop_receiver {
            drop(receiver);
            matches!(
                self.send_duplex(&sender, "after-drop", 1, None)
                    .await
                    .err()
                    .and_then(|error| error.downcast::<triton_ng_client::Error>().ok()),
                Some(triton_ng_client::Error::StreamClosed)
            )
        } else {
            sender.cancel();
            let mut cancelled = false;
            while let Some(response) = receiver.next().await {
                if let Err(triton_ng_client::Error::Grpc(status)) = response {
                    cancelled = status.code() == tonic::Code::Cancelled;
                }
            }
            cancelled
        };
        let mut cleaned = false;
        for _ in 0..10_000 {
            if self.stream_counters().await? == (0, before + 1) {
                cleaned = true;
                break;
            }
            tokio::task::yield_now().await;
        }
        Ok((cancelled, cleaned))
    }

    pub(crate) async fn duplex_deadline(&self) -> Result<(bool, bool)> {
        let (sender, mut receiver) = self.duplex(Some(Duration::from_secs(2)))?;
        self.send_duplex(&sender, "held", 1, Some("hold_until_cancelled"))
            .await?;
        let mut expired = false;
        while let Some(response) = receiver.next().await {
            if let Err(triton_ng_client::Error::Grpc(status)) = response {
                expired = status.code() == tonic::Code::DeadlineExceeded;
            }
        }
        let closed = matches!(
            self.send_duplex(&sender, "late", 1, None)
                .await
                .err()
                .and_then(|error| error.downcast::<triton_ng_client::Error>().ok()),
            Some(triton_ng_client::Error::StreamClosed)
        );
        Ok((expired, closed))
    }

    fn duplex(
        &self,
        timeout: Option<Duration>,
    ) -> Result<(InferStreamSender, InferStreamReceiver)> {
        Ok(self.inner.open_infer_stream(InferStreamOptions {
            queue_capacity: 1,
            timeout,
        })?)
    }

    async fn send_duplex(
        &self,
        sender: &InferStreamSender,
        id: &str,
        images: usize,
        behavior: Option<&str>,
    ) -> Result<()> {
        let input = self.config.mnist_blank_images(images);
        let mut parameters = HashMap::from([(
            "triton_enable_empty_final_response".into(),
            Parameter::Bool(true),
        )]);
        if let Some(behavior) = behavior {
            parameters.insert(behavior.to_owned(), Parameter::Bool(true));
        }
        sender
            .send(
                &self.config.stream_model,
                None,
                [InferInput::fp32(input.name, input.shape, input.data)],
                [&self.config.backend_output_name],
                InferOptions {
                    id: Some(id.to_owned()),
                    parameters,
                    ..Default::default()
                },
            )
            .await?;
        Ok(())
    }

    async fn wait_held(&self) -> Result<()> {
        for _ in 0..10_000 {
            if self.stream_counters().await?.0 == 1 {
                return Ok(());
            }
            tokio::task::yield_now().await;
        }
        Err(anyhow::anyhow!("stream did not enter held state"))
    }
}

fn record(digits: &mut Digits, response: InferStreamResponse) -> Result<()> {
    let InferStreamResponse::Response(response) = response else {
        return Err(anyhow::anyhow!("unexpected inference error"));
    };
    if response.outputs.is_empty() {
        if response.parameters.get("triton_final_response") != Some(&Parameter::Bool(true)) {
            return Err(anyhow::anyhow!("empty response is not final"));
        }
        digits.entry(response.id).or_default().push(None);
    } else {
        let output = response
            .outputs
            .into_iter()
            .next()
            .context("missing digit")?;
        let OutputData::Int32(values) = output.data else {
            return Err(anyhow::anyhow!("digit is not INT32"));
        };
        digits
            .entry(response.id)
            .or_default()
            .extend(values.into_iter().map(Some));
    }
    Ok(())
}
