from app.application.results import ChallengeReport


class ChallengeFailedError(Exception):
    """A challenge was rejected, with the measurements taken so far.

    Domain checks raise plain domain errors; this wraps one of them
    together with the partial report so the API layer can answer with
    numbers the client can coach from, instead of a bare message.
    """

    def __init__(
        self, *, report: ChallengeReport, failed_check: str, cause: Exception
    ) -> None:
        super().__init__(str(cause))
        self.report = report
        self.failed_check = failed_check
        self.cause = cause
