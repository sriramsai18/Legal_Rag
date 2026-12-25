"""Exception hierarchy. Failures are raised, never converted into fake answers."""


class LegalRagError(Exception):
    """Base class for all project errors."""


class ConfigError(LegalRagError):
    """Missing or invalid configuration."""


class ExtractionError(LegalRagError):
    """A PDF could not be converted into canonical text."""


class ScopeRequiredError(LegalRagError):
    """A query was issued without a document scope; the caller must ask for a contract."""


class UnknownDocumentError(LegalRagError):
    """A requested doc_id is not in the indexed corpus."""


class IndexMismatchError(LegalRagError):
    """The on-disk index does not match the corpus or embedding model; rebuild it."""


class LLMError(LegalRagError):
    """The generation endpoint failed or returned an unusable response."""
