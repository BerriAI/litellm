from litellm.proxy.client.cli.commands.debug import SpendLogMetadata, SpendLogRecord


def test_spend_log_record_handles_invalid_metadata_json():
    record = SpendLogRecord(metadata="not-valid-json")
    assert record.metadata == SpendLogMetadata()
