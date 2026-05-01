"""JWT-based requester identity resolution for the screening API.

This module provides a single helper used by API route handlers to extract a
caller identity from the ``Authorization`` header.  It is intentionally
fail-safe — a missing, expired, or malformed token never raises an HTTP error
here; it simply falls back to a safe anonymous identifier.  Rate-limiting and
access control checks that require a real identity are the responsibility of
the calling layer.
"""

from jose import JWTError, jwt

from backend.app.config import settings


def resolve_requester_id(
    authorization_header: str | None,
    fallback_user_id: str | None = None,
) -> str:
    """Extract the requester's subject ID from a JWT Authorization header.

    Attempts to decode the Bearer token found in ``authorization_header`` using
    the application's ``JWT_SECRET`` and the ``HS256`` algorithm.  If decoding
    succeeds and the token payload contains a ``sub`` claim, that value is
    returned as the requester identifier.

    Fail-safe behaviour
    -------------------
    This function never raises.  Any of the following conditions silently fall
    through to the fallback path:
        - ``authorization_header`` is ``None`` or empty.
        - The header does not start with ``"Bearer "``.
        - The token is expired, malformed, or signed with the wrong secret
          (``JWTError`` is caught and suppressed).
        - The token payload is missing the ``sub`` claim.

    Args:
        authorization_header: Raw value of the HTTP ``Authorization`` header,
                              e.g. ``"Bearer eyJhbGci..."``.  ``None`` is safe.
        fallback_user_id:     Optional caller-supplied fallback identifier used
                              when the token cannot be resolved.  Falls back to
                              ``"anonymous"`` when this is also ``None``.

    Returns:
        The ``sub`` claim from the decoded JWT, the ``fallback_user_id`` if
        provided, or ``"anonymous"`` as the last resort.

    Examples:
        >>> resolve_requester_id("Bearer <valid_token>")
        'user-uuid-from-sub-claim'
        >>> resolve_requester_id(None)
        'anonymous'
        >>> resolve_requester_id("Bearer <expired>", fallback_user_id="system")
        'system'
    """
    # Strip the "Bearer " prefix; an empty string is produced for a missing header.
    token = (authorization_header or "").removeprefix("Bearer ").strip()

    if token:
        try:
            payload = jwt.decode(token, settings.jwt_secret, algorithms=["HS256"])
            subject = payload.get("sub")
            if subject:
                return str(subject)
        except JWTError:
            # Expired, tampered, or wrongly-signed tokens are silently ignored.
            # The caller receives the fallback identity instead of an error.
            pass

    return fallback_user_id or "anonymous"