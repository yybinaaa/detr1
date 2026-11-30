"""Keep comparison batch accumulation fixed while reusing the weld YOLO trainer."""


def install(shared, physical_batch, effective_batch=6):
    if physical_batch not in (1, 2, 3, 6) or effective_batch % physical_batch:
        raise ValueError('Physical batch must divide the comparison effective batch')
    accumulation = effective_batch // physical_batch
    base = shared.RecordedDetectionTrainer

    class ComparisonDetectionTrainer(base):
        def preprocess_batch(self, batch):
            if int(self.batch_size) != physical_batch:
                raise RuntimeError('Comparison physical batch changed; start a reviewed batch plan')
            # Ultralytics changes accumulation during warmup before calling this method.
            # Keep the original LR/momentum warmup, but restore the chosen accumulation.
            self.accumulate = accumulation
            # Its first-epoch OOM handler retries with a silently reduced batch. Fail
            # instead so the queue stops and its recorded batch remains trustworthy.
            self._oom_retries = 3
            if self.report is not None:
                self.report.update(effective_batch_size=effective_batch,
                                   gradient_accumulation=accumulation,
                                   comparison_batch_policy='fixed accumulation; OOM stops the run',
                                   comparison_partial_batch_policy='native YOLO final partial batch retained')
            return super().preprocess_batch(batch)

    shared.RecordedDetectionTrainer = ComparisonDetectionTrainer
    return ComparisonDetectionTrainer


def install_classes(shared, num_classes):
    """The weld trainer builds its detection head with nc=6; the public datasets (PUBLIC.md) have their own class
    count. Wrap the trainer's DetectionModel so the head gets `num_classes`; everything else is unchanged."""
    original = shared.DetectionModel

    def detection_model(*args, nc=None, **kwargs):
        return original(*args, nc=num_classes, **kwargs)

    shared.DetectionModel = detection_model
    return detection_model

