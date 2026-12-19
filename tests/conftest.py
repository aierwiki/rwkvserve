def pytest_configure(config):
    # A reader read whose embedding count differs from ReaderRunner.image_positions is a bug that production only
    # warns about (usage.prompt_tokens and the batcher's budget go wrong): any test that triggers it fails.
    config.addinivalue_line("filterwarnings", "error::rwkvserve.inference.vision_reader.ImagePositionsWarning")
