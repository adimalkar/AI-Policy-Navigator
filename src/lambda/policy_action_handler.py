import copy
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
import json
import logging
import math
import re
from typing import Dict, Any, List, Optional, Tuple

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

_TRUE_STRINGS = {"true", "1", "yes", "on"}
_FALSE_STRINGS = {"false", "0", "no", "off"}
_SCOPE_BOOL_WORDS = (_TRUE_STRINGS - {"1"}) | (_FALSE_STRINGS - {"0"})
_DEFAULT_APPROVED_MODELS = (
    "anthropic.claude-3-sonnet-20240229-v1:0",
    "amazon.titan-text-express-v1",
)
_DATE_ONLY_PATTERN = re.compile(r"^(?:\d{4}-\d{2}-\d{2}|\d{8})$")


def _safe_repr(value: Any) -> str:
    """Format values safely without failing on Python's int-to-str digit limit."""
    try:
        return repr(value)
    except ValueError:
        return f"<{type(value).__name__} exceeding string conversion limit>"


def _coerce_bool(value: Any) -> bool:
    """Parse boolean and stringified boolean values without treating 'false' as truthy."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in _TRUE_STRINGS:
            return True
        if normalized in _FALSE_STRINGS:
            return False
    raise ValueError(f"Invalid boolean value: {_safe_repr(value)}")


def _coerce_number(value: Any, *, as_int: bool = False) -> Any:
    """Parse numeric and stringified numeric values while rejecting booleans and non-finite floats."""
    if isinstance(value, bool):
        raise ValueError(f"Invalid numeric value: {_safe_repr(value)}")
    if as_int:
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            return int(value.strip())
        raise ValueError(f"Invalid integer value: {_safe_repr(value)}")
    try:
        if isinstance(value, (int, float)):
            parsed = float(value)
        elif isinstance(value, str):
            parsed = float(value.strip())
        else:
            raise ValueError(f"Invalid numeric value: {_safe_repr(value)}")
    except OverflowError as exc:
        raise ValueError(f"Invalid numeric value: {_safe_repr(value)}") from exc
    if parsed != parsed or parsed in (float("inf"), float("-inf")):
        raise ValueError(f"Invalid numeric value: {_safe_repr(value)}")
    return parsed


def _coerce_bedrock_value(value: Any, param_type: Optional[str] = None) -> Any:
    """Coerce Amazon Bedrock Agent string-serialized parameter values using declared OpenAPI types."""
    if value is None or not isinstance(param_type, str) or not param_type.strip():
        return value
    kind = param_type.strip().lower()
    try:
        if kind == "boolean":
            return _coerce_bool(value)
        if kind == "integer":
            return _coerce_number(value, as_int=True)
        if kind == "number":
            return _coerce_number_preserving_precision(value)
        if kind == "array" and isinstance(value, str):
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else value
    except (ValueError, OverflowError, TypeError, json.JSONDecodeError):
        # Preserve raw value so policy validation can report a structured violation.
        return value
    return value


def _parse_bool_param(
    parameters: Dict[str, Any],
    key: str,
    default: bool,
    violations: List[str],
) -> Optional[bool]:
    """Read and validate a boolean parameter, appending a violation on invalid values."""
    raw = parameters.get(key, default)
    try:
        return _coerce_bool(raw)
    except ValueError:
        violations.append(
            f"Invalid {key} value ({_safe_repr(raw)}): must be a boolean."
        )
        return None


def _parse_number_param(
    parameters: Dict[str, Any],
    key: str,
    default: Any,
    violations: List[str],
    *,
    as_int: bool = False,
) -> Optional[Any]:
    """Read and validate a numeric parameter, appending a violation on invalid values."""
    raw = parameters.get(key, default)
    try:
        return _coerce_number(raw, as_int=as_int)
    except ValueError:
        expected = "an integer" if as_int else "a number"
        violations.append(
            f"Invalid {key} value ({_safe_repr(raw)}): must be {expected}."
        )
        return None


def _normalize_utc_datetime(dt: datetime) -> datetime:
    """Normalize naive or offset-aware datetimes to UTC."""
    if not isinstance(dt, datetime):
        raise ValueError("Timestamp must be a datetime instance.")
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    try:
        return dt.astimezone(timezone.utc)
    except OverflowError as exc:
        raise ValueError(
            "Timestamp overflows the supported UTC datetime range."
        ) from exc


def _parse_iso_datetime(value: str) -> datetime:
    """Parse an ISO-8601 date or datetime string into an aware UTC datetime."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Timestamp must be a non-empty ISO-8601 string.")
    stripped = value.strip()
    if _DATE_ONLY_PATTERN.fullmatch(stripped):
        parsed_date = date.fromisoformat(stripped)
        return datetime(
            parsed_date.year,
            parsed_date.month,
            parsed_date.day,
            23,
            59,
            59,
            999999,
            tzinfo=timezone.utc,
        )
    normalized = f"{stripped[:-1]}+00:00" if stripped.endswith(("Z", "z")) else stripped
    return _normalize_utc_datetime(datetime.fromisoformat(normalized))


def _parse_exact_decimal(value: Any) -> Decimal:
    """Parse an int, finite float, or numeric string into an exact finite Decimal."""
    if isinstance(value, bool):
        raise ValueError(f"Invalid numeric value: {_safe_repr(value)}")
    if isinstance(value, int):
        parsed = Decimal(value)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Invalid numeric value: {_safe_repr(value)}")
        parsed = Decimal(str(value))
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"Invalid numeric value: {_safe_repr(value)}")
        try:
            parsed = Decimal(stripped)
        except InvalidOperation as exc:
            raise ValueError(f"Invalid numeric value: {_safe_repr(value)}") from exc
    else:
        raise ValueError(f"Invalid numeric value: {_safe_repr(value)}")
    if not parsed.is_finite():
        raise ValueError(f"Invalid numeric value: {_safe_repr(value)}")
    return parsed


def _coerce_number_preserving_precision(value: Any) -> Any:
    """Parse a number to float only when conversion does not lose precision."""
    parsed = _coerce_number(value, as_int=False)
    if isinstance(value, (int, str)):
        exact = _parse_exact_decimal(value)
        if _parse_exact_decimal(parsed) != exact:
            return value.strip() if isinstance(value, str) else value
    return parsed


def _parse_catalog_threshold(rules: Dict[str, Any], key: str) -> Optional[Decimal]:
    """Parse a numeric policy catalog threshold, returning None when invalid."""
    if key not in rules:
        return None
    try:
        return _parse_exact_decimal(rules[key])
    except ValueError:
        return None


def _parse_catalog_bool(
    rules: Dict[str, Any],
    key: str,
    violations: List[str],
) -> Optional[bool]:
    """Validate a boolean policy catalog flag, failing closed when invalid."""
    if key in rules and isinstance(rules[key], bool):
        return rules[key]
    violations.append(
        f"Invalid policy catalog {key} value "
        f"({_safe_repr(rules.get(key))}): must be a boolean."
    )
    return None


def _compare_numeric_threshold(
    raw_value: Any,
    parsed_float: float,
    threshold: Any,
) -> int:
    """Compare raw numeric input to a threshold without sub-ULP rounding loss."""
    try:
        exact_value = _parse_exact_decimal(raw_value)
        exact_threshold = _parse_exact_decimal(threshold)
        if exact_value < exact_threshold:
            return -1
        if exact_value > exact_threshold:
            return 1
        return 0
    except (InvalidOperation, ValueError):
        if parsed_float < threshold:
            return -1
        if parsed_float > threshold:
            return 1
        return 0


def _format_numeric_label(raw_value: Any, parsed_float: float) -> Any:
    """Preserve exact string/integer representation in violation messages."""
    if isinstance(raw_value, str):
        return raw_value.strip()
    if isinstance(raw_value, int) and not isinstance(raw_value, bool):
        return raw_value
    return parsed_float


def _scope_numbers_match(actual: Any, expected: Any) -> bool:
    """Compare numeric scope constraints without overflow or precision loss."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        return False
    if isinstance(actual, int) and isinstance(expected, int):
        return actual == expected
    try:
        return _parse_exact_decimal(actual) == _parse_exact_decimal(expected)
    except (InvalidOperation, ValueError):
        return False


def _scope_values_match(actual: Any, expected: Any) -> bool:
    """Compare an observed parameter value against a registered exception scope constraint."""
    if isinstance(expected, bool):
        if isinstance(actual, bool):
            return actual is expected
        if isinstance(actual, str):
            normalized_actual = actual.strip().lower()
            if normalized_actual in _SCOPE_BOOL_WORDS:
                return _coerce_bool(normalized_actual) is expected
        return False
    if isinstance(expected, (int, float)):
        return _scope_numbers_match(actual, expected)
    if isinstance(expected, str):
        if isinstance(actual, bool):
            normalized_expected = expected.strip().lower()
            if normalized_expected in _SCOPE_BOOL_WORDS:
                return _coerce_bool(normalized_expected) is actual
            return False
        if isinstance(actual, (int, float)):
            return _scope_numbers_match(actual, expected)
        return isinstance(actual, str) and actual.strip().lower() == expected.strip().lower()
    return actual == expected


def _match_exception_scope(scope: Dict[str, Any], parameters: Dict[str, Any]) -> List[str]:
    """Return mismatch descriptions for any exception scope constraint not satisfied by parameters."""
    mismatches: List[str] = []
    for key, expected in scope.items():
        if key not in parameters or parameters[key] is None:
            mismatches.append(f"missing required scope parameter '{key}'")
            continue
        actual = parameters[key]
        if isinstance(expected, (list, tuple, set, frozenset)):
            if not any(_scope_values_match(actual, candidate) for candidate in expected):
                mismatches.append(
                    f"'{key}'={_safe_repr(actual)} not in allowed scope "
                    f"{_safe_repr(list(expected))}"
                )
        elif not _scope_values_match(actual, expected):
            mismatches.append(
                f"'{key}'={_safe_repr(actual)} does not match required "
                f"{_safe_repr(expected)}"
            )
    return mismatches


def _extract_request_body_properties(event: Dict[str, Any]) -> List[Any]:
    """Validate and extract requestBody.content['application/json'].properties from a Bedrock event."""
    cursor: Any = event.get("requestBody")
    if cursor is None:
        return []
    path = "requestBody"
    if not isinstance(cursor, dict):
        raise ValueError(f"Malformed Bedrock event: '{path}' must be an object.")

    for key in ("content", "application/json"):
        path = f"{path}.{key}"
        cursor = cursor.get(key)
        if cursor is None:
            return []
        if not isinstance(cursor, dict):
            raise ValueError(f"Malformed Bedrock event: '{path}' must be an object.")

    properties = cursor.get("properties")
    if properties is None:
        return []
    if not isinstance(properties, list):
        raise ValueError(f"Malformed Bedrock event: '{path}.properties' must be a list.")
    return properties


def _extract_bedrock_parameters(event: Dict[str, Any]) -> Dict[str, Any]:
    """Extract and coerce Bedrock Agent action parameters and JSON requestBody properties."""
    raw_parameters = event.get("parameters")
    if raw_parameters is None:
        parameters: List[Any] = []
    elif isinstance(raw_parameters, list):
        parameters = raw_parameters
    else:
        raise ValueError("Malformed Bedrock event: 'parameters' must be a list.")

    request_body = _extract_request_body_properties(event)

    param_dict: Dict[str, Any] = {}
    for item in [*parameters, *request_body]:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        param_dict[name.strip()] = _coerce_bedrock_value(item.get("value"), item.get("type"))
    return param_dict


class PolicyActionHandler:
    """
    Core Lambda handler for Amazon Bedrock Agent Action Groups.
    Processes structured event payloads emitted by Bedrock Agents,
    executes policy validation rules, and formats standardized OpenAPI responses.
    """

    def __init__(self):
        # In-memory policy rules catalog (can be extended to DynamoDB/S3)
        self.policy_catalog = {
            "DATA_RETENTION": {
                "max_days": 90,
                "encryption_required": True,
                "classification": ["CONFIDENTIAL", "RESTRICTED", "INTERNAL"]
            },
            "ACCESS_CONTROL": {
                "mfa_mandatory": True,
                "session_timeout_minutes": 15,
                "least_privilege_enforced": True
            },
            "AI_MODEL_USAGE": {
                "require_pii_filtering": True,
                "approved_providers": ["anthropic", "amazon"]
            },
            "INFRASTRUCTURE_SECURITY": {
                "allow_public_s3": False,
                "min_tls_version": 1.2,
                "require_vpc_endpoints": True
            }
        }
        # In-memory approved compliance exceptions map
        self.active_exceptions: Dict[str, Dict[str, Any]] = {}

    def register_exception(
        self,
        policy_type: str,
        exception_id: str,
        justification: str,
        approved_by: str,
        expires_at: Optional[str] = None,
        scope: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Registers an approved enterprise compliance exception/waiver with optional
        ISO-8601 expiration timestamp and parameter scope constraints.
        """
        if not isinstance(policy_type, str) or not policy_type.strip():
            raise ValueError("policy_type must be a non-empty string.")
        policy_key = policy_type.strip().upper()
        if policy_key not in self.policy_catalog:
            raise ValueError(
                f"Unknown policy category: {policy_type}. Valid categories: {list(self.policy_catalog.keys())}"
            )

        if not isinstance(exception_id, str) or not exception_id.strip():
            raise ValueError("exception_id must be a non-empty string.")
        if not isinstance(justification, str) or not justification.strip():
            raise ValueError("justification must be a non-empty string.")
        if not isinstance(approved_by, str) or not approved_by.strip():
            raise ValueError("approved_by must be a non-empty string.")

        normalized_expires_at: Optional[str] = None
        if expires_at is not None:
            _parse_iso_datetime(expires_at)
            normalized_expires_at = expires_at.strip()

        normalized_scope: Optional[Dict[str, Any]] = None
        if scope is not None:
            if not isinstance(scope, dict):
                raise ValueError(
                    "scope must be a dictionary mapping parameter names "
                    "to expected values."
                )
            if not scope:
                raise ValueError(
                    "scope must not be empty when provided; "
                    "pass scope=None for an unscoped exception."
                )
            cleaned_scope: Dict[str, Any] = {}
            for key, val in scope.items():
                if not isinstance(key, str) or not key.strip():
                    raise ValueError("All scope keys must be non-empty strings.")
                cleaned_key = key.strip()
                if cleaned_key in cleaned_scope:
                    raise ValueError(f"Duplicate scope key after normalization: {cleaned_key!r}.")
                cleaned_scope[cleaned_key] = copy.deepcopy(val)
            normalized_scope = cleaned_scope

        exc_id = exception_id.strip()
        record = {
            "policy_type": policy_key,
            "exception_id": exc_id,
            "justification": justification.strip(),
            "approved_by": approved_by.strip(),
            "expires_at": normalized_expires_at,
            "scope": normalized_scope,
            "active": True
        }
        self.active_exceptions[exc_id] = record
        return copy.deepcopy(record)

    def revoke_exception(
        self,
        exception_id: str,
        revoked_by: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Deactivates a previously registered compliance exception."""
        if not isinstance(exception_id, str) or not exception_id.strip():
            raise ValueError("exception_id must be a non-empty string.")
        exc_id = exception_id.strip()
        if exc_id not in self.active_exceptions:
            raise ValueError(f"Unknown exception_id: {exc_id}")

        record = self.active_exceptions[exc_id]
        if not isinstance(record, dict):
            raise ValueError(
                f"Exception {exc_id} record is corrupted and cannot be revoked."
            )
        record["active"] = False
        record["revoked_at"] = datetime.now(timezone.utc).isoformat()
        if isinstance(revoked_by, str) and revoked_by.strip():
            record["revoked_by"] = revoked_by.strip()
        if isinstance(reason, str) and reason.strip():
            record["revocation_reason"] = reason.strip()
        return copy.deepcopy(record)

    def _evaluate_exception(
        self,
        exception_id: Optional[str],
        policy_key: str,
        parameters: Dict[str, Any],
        evaluation_time: Optional[datetime] = None,
    ) -> Tuple[bool, Optional[str]]:
        """Validate whether a referenced exception is active, unexpired, and matches policy and scope."""
        if exception_id is None or (isinstance(exception_id, str) and not exception_id.strip()):
            return False, None

        if not isinstance(exception_id, str):
            return False, f"Invalid exception_id ({_safe_repr(exception_id)}): must be a string."
        exc_id = exception_id.strip()
        if exc_id not in self.active_exceptions:
            return False, f"Exception {exc_id} was not found."

        exc = self.active_exceptions[exc_id]
        if not isinstance(exc, dict):
            return (
                False,
                f"Exception {exc_id} record is corrupted and cannot be applied.",
            )

        if exc.get("active") is not True:
            return False, f"Exception {exc_id} is inactive or has been revoked."

        if exc.get("policy_type") != policy_key:
            return (
                False,
                f"Exception {exc_id} is scoped to {exc.get('policy_type')}, not {policy_key}.",
            )

        expires_at = exc.get("expires_at")
        if expires_at is not None:
            try:
                expires_dt = _parse_iso_datetime(expires_at)
            except ValueError:
                return (
                    False,
                    f"Exception {exc_id} has invalid expiration timestamp ({_safe_repr(expires_at)}) and cannot be applied.",
                )
            now = _normalize_utc_datetime(evaluation_time) if evaluation_time is not None else datetime.now(timezone.utc)
            if now >= expires_dt:
                return False, f"Exception {exc_id} expired at {expires_at} and cannot be applied."

        scope = exc.get("scope")
        if scope is not None:
            if not isinstance(scope, dict) or not scope:
                return (
                    False,
                    f"Exception {exc_id} has invalid scope configuration "
                    f"({_safe_repr(scope)}) and cannot be applied.",
                )
            mismatches = _match_exception_scope(scope, parameters)
            if mismatches:
                return False, f"Exception {exc_id} scope mismatch: {'; '.join(mismatches)}."

        return True, f"Exception {exc_id} approved by {exc.get('approved_by')}: {exc.get('justification')}"

    def evaluate_compliance(
        self,
        policy_type: str,
        parameters: Dict[str, Any],
        exception_id: Optional[str] = None,
        evaluation_time: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """
        Validates whether provided configuration parameters adhere to organization standards.
        Checks for registered waivers/exceptions if an exception_id is provided.
        """
        if not isinstance(policy_type, str) or not policy_type.strip():
            return {
                "compliant": False,
                "reason": f"Unknown policy category: {_safe_repr(policy_type)}. Valid categories: {list(self.policy_catalog.keys())}"
            }

        policy_key = policy_type.strip().upper()
        if policy_key not in self.policy_catalog:
            return {
                "compliant": False,
                "reason": f"Unknown policy category: {policy_type}. Valid categories: {list(self.policy_catalog.keys())}"
            }

        if not isinstance(parameters, dict):
            return {
                "compliant": False,
                "policy_type": policy_type,
                "violations": ["Invalid parameters payload: must be a dictionary."],
                "status": "REJECTED",
                "has_exception": False,
                "exception_note": None,
            }

        params = parameters
        rules = self.policy_catalog[policy_key]
        if not isinstance(rules, dict):
            return {
                "compliant": False,
                "policy_type": policy_type,
                "violations": [
                    f"Invalid policy catalog configuration for {policy_key}: "
                    "must be a dictionary."
                ],
                "status": "REJECTED",
                "has_exception": False,
                "exception_note": None,
            }
        violations: List[str] = []

        if policy_key == "DATA_RETENTION":
            retention_days = _parse_number_param(
                params, "retention_days", 0, violations, as_int=True
            )
            max_days = _parse_catalog_threshold(rules, "max_days")
            if retention_days is not None:
                if retention_days < 0:
                    violations.append(
                        f"Retention period ({_safe_repr(retention_days)} days) "
                        "must be non-negative."
                    )
                elif max_days is None:
                    violations.append(
                        "Invalid policy catalog max_days value "
                        f"({_safe_repr(rules.get('max_days'))}): "
                        "must be a finite number."
                    )
                elif Decimal(retention_days) > max_days:
                    violations.append(
                        f"Retention period ({_safe_repr(retention_days)} days) "
                        f"exceeds maximum allowed ({_safe_repr(rules['max_days'])} "
                        "days)."
                    )

            encrypted = _parse_bool_param(params, "encrypted", False, violations)
            encryption_required = _parse_catalog_bool(
                rules, "encryption_required", violations
            )
            if encryption_required is True and encrypted is False:
                violations.append("Data encryption at rest is mandatory under enterprise retention policy.")

            if "classification" in params:
                raw_classification = params["classification"]
                raw_allowed_classifications = rules.get("classification", [])
                allowed_classifications = (
                    raw_allowed_classifications
                    if isinstance(raw_allowed_classifications, (list, tuple, set, frozenset))
                    else []
                )
                normalized_allowed = [
                    item.strip().upper()
                    for item in allowed_classifications
                    if isinstance(item, str) and item.strip()
                ]
                if not isinstance(raw_classification, str) or not raw_classification.strip():
                    violations.append(
                        f"Data classification ({_safe_repr(raw_classification)}) "
                        f"must be one of {_safe_repr(allowed_classifications)}."
                    )
                elif raw_classification.strip().upper() not in normalized_allowed:
                    violations.append(
                        f"Data classification ({_safe_repr(raw_classification)}) "
                        f"is not in allowed levels "
                        f"{_safe_repr(allowed_classifications)}."
                    )

        elif policy_key == "ACCESS_CONTROL":
            mfa_enabled = _parse_bool_param(params, "mfa_enabled", False, violations)
            mfa_mandatory = _parse_catalog_bool(rules, "mfa_mandatory", violations)
            if mfa_mandatory is True and mfa_enabled is False:
                violations.append("Multi-Factor Authentication (MFA) must be enabled.")

            if "session_timeout_minutes" in params:
                max_timeout_raw = rules.get("session_timeout_minutes")
                max_timeout_exact = _parse_catalog_threshold(
                    rules, "session_timeout_minutes"
                )
                timeout_minutes = _parse_number_param(
                    params,
                    "session_timeout_minutes",
                    max_timeout_raw,
                    violations,
                    as_int=False,
                )
                if timeout_minutes is not None:
                    raw_timeout = params["session_timeout_minutes"]
                    timeout_label = _format_numeric_label(raw_timeout, timeout_minutes)
                    if _compare_numeric_threshold(raw_timeout, timeout_minutes, 0) <= 0:
                        violations.append(
                            f"Session timeout ({timeout_label} minutes) "
                            "must be greater than zero."
                        )
                    elif max_timeout_exact is None:
                        violations.append(
                            "Invalid policy catalog session_timeout_minutes value "
                            f"({_safe_repr(max_timeout_raw)}): "
                            "must be a finite number."
                        )
                    elif (
                        _compare_numeric_threshold(
                            raw_timeout, timeout_minutes, max_timeout_raw
                        )
                        > 0
                    ):
                        violations.append(
                            f"Session timeout ({timeout_label} minutes) "
                            "exceeds maximum allowed "
                            f"({_safe_repr(max_timeout_raw)} minutes)."
                        )

            if "least_privilege_enforced" in params:
                least_privilege = _parse_bool_param(params, "least_privilege_enforced", True, violations)
                least_privilege_required = _parse_catalog_bool(
                    rules, "least_privilege_enforced", violations
                )
                if least_privilege_required is True and least_privilege is False:
                    violations.append("Least privilege access control must be enforced.")

        elif policy_key == "AI_MODEL_USAGE":
            if "approved_models" in rules:
                raw_approved_models = rules["approved_models"]
                approved_models = (
                    raw_approved_models
                    if isinstance(raw_approved_models, (list, tuple, set, frozenset))
                    else []
                )
            else:
                approved_models = list(_DEFAULT_APPROVED_MODELS)
            approved_providers_raw = rules.get("approved_providers")
            raw_model_id = params.get("model_id", "")
            model_id = (
                raw_model_id.strip() if isinstance(raw_model_id, str) else raw_model_id
            )

            if not isinstance(model_id, str) or model_id not in approved_models:
                model_label = (
                    raw_model_id
                    if isinstance(raw_model_id, str)
                    else _safe_repr(raw_model_id)
                )
                violations.append(
                    f"Model {model_label} is not on the enterprise approved list."
                )
            elif "approved_providers" in rules:
                if not isinstance(approved_providers_raw, (list, tuple, set, frozenset)):
                    allowed_providers = set()
                else:
                    allowed_providers = {
                        p.strip().lower()
                        for p in approved_providers_raw
                        if isinstance(p, str) and p.strip()
                    }
                provider = (
                    model_id.split(".", 1)[0].strip().lower()
                    if "." in model_id
                    else ""
                )
                if provider not in allowed_providers:
                    violations.append(
                        f"Model provider {provider!r} for {raw_model_id} "
                        f"is not in approved providers {_safe_repr(approved_providers_raw)}."
                    )
            pii_filtering = _parse_bool_param(
                params, "pii_filtering_enabled", False, violations
            )
            require_pii_filtering = _parse_catalog_bool(
                rules, "require_pii_filtering", violations
            )
            if require_pii_filtering is True and pii_filtering is False:
                violations.append(
                    "PII filtering guardrails must be enabled "
                    "for all Generative AI usage."
                )

        elif policy_key == "INFRASTRUCTURE_SECURITY":
            allow_public_s3 = _parse_bool_param(params, "allow_public_s3", True, violations)
            catalog_allow_public_s3 = _parse_catalog_bool(
                rules, "allow_public_s3", violations
            )
            if catalog_allow_public_s3 is False and allow_public_s3 is True:
                violations.append("Public S3 bucket access is strictly prohibited under infrastructure security policy.")

            min_tls_raw = rules.get("min_tls_version")
            min_tls_exact = _parse_catalog_threshold(rules, "min_tls_version")
            tls_version = _parse_number_param(
                params, "tls_version", 1.0, violations, as_int=False
            )
            if tls_version is not None:
                raw_tls = params.get("tls_version", 1.0)
                if min_tls_exact is None:
                    violations.append(
                        "Invalid policy catalog min_tls_version value "
                        f"({_safe_repr(min_tls_raw)}): must be a finite number."
                    )
                elif (
                    _compare_numeric_threshold(raw_tls, tls_version, min_tls_raw) < 0
                ):
                    tls_label = _format_numeric_label(raw_tls, tls_version)
                    violations.append(
                        f"TLS version ({tls_label}) does not meet "
                        f"minimum requirement ({_safe_repr(min_tls_raw)})."
                    )

            use_vpc_endpoint = _parse_bool_param(params, "use_vpc_endpoint", False, violations)
            require_vpc_endpoints = _parse_catalog_bool(
                rules, "require_vpc_endpoints", violations
            )
            if require_vpc_endpoints is True and use_vpc_endpoint is False:
                violations.append("VPC endpoints are required for private internal AWS communications.")

        has_active_exception, exception_note = self._evaluate_exception(
            exception_id,
            policy_key,
            params,
            evaluation_time=evaluation_time,
        )

        is_compliant = len(violations) == 0 or has_active_exception
        status = "APPROVED_WITH_EXCEPTION" if (has_active_exception and len(violations) > 0) else ("APPROVED" if is_compliant else "REJECTED")

        return {
            "compliant": is_compliant,
            "policy_type": policy_type,
            "violations": violations,
            "status": status,
            "has_exception": has_active_exception,
            "exception_note": exception_note
        }

    def evaluate_multi_policy_audit(
        self,
        audit_request: Dict[str, Dict[str, Any]],
        evaluation_time: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """
        Executes a comprehensive multi-policy compliance audit across all domains.
        Computes aggregate compliance index, maps violations, and synthesizes remediation roadmap.
        """
        if not isinstance(audit_request, dict):
            raise ValueError("audit_request must be a dictionary mapping policy types to parameter dictionaries.")

        seen_policies: Dict[str, Any] = {}
        for p_type in audit_request:
            if isinstance(p_type, str) and p_type.strip():
                canonical = p_type.strip().upper()
                if canonical in self.policy_catalog:
                    if canonical in seen_policies:
                        raise ValueError(
                            f"Duplicate policy domain in audit_request: {p_type!r} conflicts with {seen_policies[canonical]!r}."
                        )
                    seen_policies[canonical] = p_type

        domain_results: Dict[str, Any] = {}
        total_policies = len(audit_request)
        compliant_count = 0
        all_violations: List[Dict[str, Any]] = []
        waived_violations: List[Dict[str, Any]] = []

        for p_type, params in audit_request.items():
            exc_id = params.get("exception_id") if isinstance(params, dict) else None
            res = self.evaluate_compliance(
                p_type,
                params,
                exception_id=exc_id,
                evaluation_time=evaluation_time,
            )
            domain_results[p_type] = res
            is_compliant = res.get("compliant", False)
            if is_compliant:
                compliant_count += 1
            for v in res.get("violations", []):
                item = {
                    "policy": p_type,
                    "violation": v,
                    "severity": "CRITICAL" if ("prohibited" in v or "mandatory" in v or "MFA" in v) else "HIGH",
                }
                if is_compliant and res.get("has_exception"):
                    item["exception_note"] = res.get("exception_note")
                    waived_violations.append(item)
                else:
                    all_violations.append(item)
            if "reason" in res and not res.get("violations"):
                all_violations.append({
                    "policy": p_type,
                    "violation": res["reason"],
                    "severity": "HIGH",
                })

        compliance_score = round((compliant_count / total_policies) * 100.0, 1) if total_policies > 0 else 0.0
        overall_status = (
            "COMPLIANT"
            if (total_policies > 0 and compliant_count == total_policies)
            else "ACTION_REQUIRED"
        )

        return {
            "total_domains_audited": total_policies,
            "compliant_domains": compliant_count,
            "compliance_score_pct": compliance_score,
            "overall_status": overall_status,
            "domain_results": domain_results,
            "total_violations": len(all_violations),
            "remediation_items": all_violations,
            "waived_violations": len(waived_violations),
            "waived_items": waived_violations,
        }

    def _format_bedrock_response(
        self,
        action_group: str,
        api_path: str,
        http_method: str,
        status_code: int,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Format a standardized Amazon Bedrock Agent Action Group response envelope."""
        return {
            "messageVersion": "1.0",
            "response": {
                "actionGroup": action_group,
                "apiPath": api_path,
                "httpMethod": http_method,
                "httpStatusCode": status_code,
                "responseBody": {
                    "application/json": {
                        "body": json.dumps(payload)
                    }
                },
            },
        }

    def handle_bedrock_event(self, event: Dict[str, Any]) -> Dict[str, Any]:
        """
        Entry point to parse Amazon Bedrock Agent OpenAPI action invocation event.
        """
        try:
            serialized_event = json.dumps(event, default=str)
        except (TypeError, ValueError):
            serialized_event = _safe_repr(event)
        logger.info(f"Received Bedrock Agent Event: {serialized_event}")

        if not isinstance(event, dict):
            return self._format_bedrock_response(
                "",
                "",
                "POST",
                400,
                {"compliant": False, "reason": "Malformed Bedrock event: event must be a JSON object."},
            )

        action_group = event.get("actionGroup") or ""
        api_path = event.get("apiPath") or ""
        http_method = event.get("httpMethod") or "POST"

        try:
            param_dict = _extract_bedrock_parameters(event)
        except ValueError as exc:
            return self._format_bedrock_response(
                action_group,
                api_path,
                http_method,
                400,
                {"compliant": False, "reason": str(exc)},
            )

        policy_type = param_dict["policy_type"] if "policy_type" in param_dict else "DATA_RETENTION"
        exception_id = param_dict.get("exception_id")
        result = self.evaluate_compliance(policy_type, param_dict, exception_id=exception_id)
        status_code = 400 if "reason" in result else 200

        return self._format_bedrock_response(action_group, api_path, http_method, status_code, result)


# Global handler instance
_handler = PolicyActionHandler()

def lambda_handler(event: Dict[str, Any], context: Any) -> Dict[str, Any]:
    """AWS Lambda entry point function."""
    return _handler.handle_bedrock_event(event)
