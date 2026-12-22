#[path = "common/mod.rs"]
mod common;

use anyhow::Result;
use common::sut::Sut;
use std::collections::BTreeMap;

#[tokio::test]
async fn a_bidirectional_rpc_accepts_more_requests_after_its_first_response() -> Result<()> {
    let sut = Sut::new("mnist", &["mnist_stream"]).await?;
    let digit = sut.infer_digit().await?;

    let actual = sut.duplex_roundtrip(2).await?;

    let expected = BTreeMap::from([
        ("first".to_string(), vec![Some(digit), Some(digit), None]),
        ("second".to_string(), vec![Some(digit), None]),
    ]);
    assert_eq!(actual, expected);
    Ok(())
}

#[tokio::test]
async fn an_empty_final_response_finishes_its_request_without_closing_the_rpc() -> Result<()> {
    let sut = Sut::new("mnist", &["mnist_stream"]).await?;
    let digit = sut.infer_digit().await?;

    let actual = sut.duplex_roundtrip(0).await?;

    let expected = BTreeMap::from([
        ("first".to_string(), vec![None]),
        ("second".to_string(), vec![Some(digit), None]),
    ]);
    assert_eq!(actual, expected);
    Ok(())
}

#[tokio::test]
async fn a_request_error_does_not_prevent_later_requests_on_the_same_rpc() -> Result<()> {
    let sut = Sut::new("mnist", &["mnist_stream"]).await?;
    let digit = sut.infer_digit().await?;

    let actual = sut.duplex_request_error().await?;

    let expected = (
        true,
        BTreeMap::from([("good".to_string(), vec![Some(digit), None])]),
    );
    assert_eq!(actual, expected);
    Ok(())
}

#[tokio::test]
async fn explicit_rpc_cancellation_reaches_the_server_and_terminates_the_reader() -> Result<()> {
    let sut = Sut::new("mnist_stream", &[]).await?;

    let actual = sut.duplex_cancel(false).await?;

    let expected = (true, true);
    assert_eq!(actual, expected);
    Ok(())
}

#[tokio::test]
async fn dropping_the_reader_cancels_server_work_and_closes_senders() -> Result<()> {
    let sut = Sut::new("mnist_stream", &[]).await?;

    let actual = sut.duplex_cancel(true).await?;

    let expected = (true, true);
    assert_eq!(actual, expected);
    Ok(())
}

#[tokio::test]
async fn the_rpc_deadline_remains_active_after_response_headers_arrive() -> Result<()> {
    let sut = Sut::new("mnist_stream", &[]).await?;

    let actual = sut.duplex_deadline().await?;

    let expected = (true, true);
    assert_eq!(actual, expected);
    Ok(())
}
