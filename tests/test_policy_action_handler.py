from datetime import datetime, timedelta, timezone
import importlib
import json
import unittest

policy_module = importlib.import_module("src.lambda.policy_action_handler")
PolicyActionHandler = policy_module.PolicyActionHandler
lambda_handler = policy_module.lambda_handler


class TestPolicyActionHandler(unittest.TestCase):
    def setUp(self):
        self.handler = PolicyActionHandler()

    def test_data_retention_compliance(self):
        # Compliant payload
        res = self.handler.evaluate_compliance("DATA_RETENTION", {"retention_days": 60, "encrypted": True})
        self.assertTrue(res["compliant"])
        self.assertEqual(res["status"], "APPROVED")

        # Non-compliant payload (days exceed 90, unencrypted)
        res_fail = self.handler.evaluate_compliance("DATA_RETENTION", {"retention_days": 180, "encrypted": False})
        self.assertFalse(res_fail["compliant"])
        self.assertEqual(res_fail["status"], "REJECTED")
        self.assertEqual(len(res_fail["violations"]), 2)

    def test_exception_handling(self):
        # Register exception for legacy system
        self.handler.register_exception(
            policy_type="DATA_RETENTION",
            exception_id="EXC-2026-001",
            justification="Legacy archival DB migration in flight",
            approved_by="Security Governance Lead"
        )

        # Evaluate with exception
        res = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 365, "encrypted": False},
            exception_id="EXC-2026-001"
        )
        self.assertTrue(res["compliant"])
        self.assertEqual(res["status"], "APPROVED_WITH_EXCEPTION")
        self.assertTrue(res["has_exception"])
        self.assertIn("EXC-2026-001", res["exception_note"])

    def test_multi_policy_audit(self):
        audit_payload = {
            "ACCESS_CONTROL": {"mfa_enabled": True},
            "INFRASTRUCTURE_SECURITY": {"allow_public_s3": False, "tls_version": 1.3, "use_vpc_endpoint": True},
            "AI_MODEL_USAGE": {"model_id": "unapproved-gpt-model", "pii_filtering_enabled": False}
        }
        report = self.handler.evaluate_multi_policy_audit(audit_payload)
        self.assertEqual(report["total_domains_audited"], 3)
        self.assertEqual(report["compliant_domains"], 2)
        self.assertAlmostEqual(report["compliance_score_pct"], 66.7, places=1)
        self.assertEqual(report["overall_status"], "ACTION_REQUIRED")
        self.assertGreaterEqual(report["total_violations"], 2)

    def test_bedrock_event_stringified_parameters_rejected_properly(self):
        # Stringified "false" and "180" must not be treated as truthy or raise TypeError
        event = {
            "actionGroup": "PolicyActions",
            "apiPath": "/evaluate",
            "httpMethod": "POST",
            "parameters": [
                {"name": "policy_type", "type": "string", "value": "DATA_RETENTION"},
                {"name": "retention_days", "type": "integer", "value": "180"},
                {"name": "encrypted", "type": "boolean", "value": "false"},
            ],
            "requestBody": None,
        }
        response = self.handler.handle_bedrock_event(event)
        action_resp = response["response"]
        self.assertEqual(action_resp["httpStatusCode"], 200)
        body = json.loads(action_resp["responseBody"]["application/json"]["body"])
        self.assertFalse(body["compliant"])
        self.assertEqual(body["status"], "REJECTED")
        self.assertEqual(len(body["violations"]), 2)

    def test_bedrock_event_infrastructure_and_exception_forwarding(self):
        self.handler.register_exception(
            policy_type="INFRASTRUCTURE_SECURITY",
            exception_id="EXC-INFRA-42",
            justification="Temporary sandbox test",
            approved_by="Cloud Security",
        )
        event = {
            "actionGroup": "PolicyActions",
            "apiPath": "/evaluate",
            "httpMethod": "POST",
            "parameters": None,
            "requestBody": {
                "content": {
                    "application/json": {
                        "properties": [
                            {"name": "policy_type", "type": "string", "value": "INFRASTRUCTURE_SECURITY"},
                            {"name": "allow_public_s3", "type": "boolean", "value": "false"},
                            {"name": "tls_version", "type": "number", "value": "1.1"},
                            {"name": "use_vpc_endpoint", "type": "boolean", "value": "false"},
                            {"name": "exception_id", "type": "string", "value": "EXC-INFRA-42"},
                        ]
                    }
                }
            },
        }
        response = self.handler.handle_bedrock_event(event)
        action_resp = response["response"]
        self.assertEqual(action_resp["httpStatusCode"], 200)
        body = json.loads(action_resp["responseBody"]["application/json"]["body"])
        self.assertTrue(body["compliant"])
        self.assertEqual(body["status"], "APPROVED_WITH_EXCEPTION")
        self.assertTrue(body["has_exception"])
        self.assertEqual(len(body["violations"]), 2)

    def test_bedrock_event_unknown_policy_returns_400(self):
        event = {
            "actionGroup": "PolicyActions",
            "apiPath": "/evaluate",
            "httpMethod": "POST",
            "parameters": [
                {"name": "policy_type", "type": "string", "value": "NON_EXISTENT_POLICY"},
                {"name": None, "type": "string", "value": "ignored"},
            ],
        }
        response = self.handler.handle_bedrock_event(event)
        self.assertEqual(response["response"]["httpStatusCode"], 400)
        body = json.loads(response["response"]["responseBody"]["application/json"]["body"])
        self.assertFalse(body["compliant"])
        self.assertIn("Unknown policy category", body["reason"])

    def test_stringified_false_booleans_and_invalid_values_handled_safely(self):
        # ACCESS_CONTROL with string "false" must fail MFA check
        res_mfa = self.handler.evaluate_compliance("ACCESS_CONTROL", {"mfa_enabled": "false"})
        self.assertFalse(res_mfa["compliant"])
        self.assertEqual(res_mfa["status"], "REJECTED")

        # AI_MODEL_USAGE with string "false" must fail PII guardrail check
        res_ai = self.handler.evaluate_compliance(
            "AI_MODEL_USAGE",
            {"model_id": "anthropic.claude-3-sonnet-20240229-v1:0", "pii_filtering_enabled": "false"},
        )
        self.assertFalse(res_ai["compliant"])
        self.assertEqual(len(res_ai["violations"]), 1)

        # Invalid numeric/boolean values produce structured violations instead of crashing
        res_invalid_retention = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": "not-an-int", "encrypted": "maybe"},
        )
        self.assertFalse(res_invalid_retention["compliant"])
        self.assertEqual(len(res_invalid_retention["violations"]), 2)

        res_negative_retention = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": -10, "encrypted": True},
        )
        self.assertFalse(res_negative_retention["compliant"])
        self.assertEqual(len(res_negative_retention["violations"]), 1)

        res_invalid_tls = self.handler.evaluate_compliance(
            "INFRASTRUCTURE_SECURITY",
            {"allow_public_s3": "false", "tls_version": "nan", "use_vpc_endpoint": "true"},
        )
        self.assertFalse(res_invalid_tls["compliant"])
        self.assertEqual(len(res_invalid_tls["violations"]), 1)

    def test_lambda_handler_entrypoint(self):
        event = {
            "actionGroup": "PolicyActions",
            "apiPath": "/evaluate",
            "httpMethod": "POST",
            "parameters": [
                {"name": "policy_type", "type": "string", "value": "access_control"},
                {"name": "mfa_enabled", "type": "boolean", "value": "true"},
            ],
        }
        response = lambda_handler(event, None)
        self.assertEqual(response["messageVersion"], "1.0")
        body = json.loads(response["response"]["responseBody"]["application/json"]["body"])
        self.assertTrue(body["compliant"])
        self.assertEqual(body["status"], "APPROVED")

    def test_exception_expiration_enforced_with_iso_datetimes_and_dates(self):
        self.handler.register_exception(
            policy_type="DATA_RETENTION",
            exception_id="EXC-EXP-ISO",
            justification="Temporary migration window",
            approved_by="Security Governance Lead",
            expires_at="2026-06-01T12:00:00Z",
        )
        self.handler.register_exception(
            policy_type="DATA_RETENTION",
            exception_id="EXC-EXP-DATE",
            justification="End-of-day waiver",
            approved_by="Security Governance Lead",
            expires_at="2026-06-01",
        )

        before_iso = datetime(2026, 6, 1, 11, 59, 59, tzinfo=timezone.utc)
        at_iso = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
        end_of_date = datetime(2026, 6, 1, 23, 0, 0, tzinfo=timezone.utc)
        after_date = datetime(2026, 6, 2, 0, 0, 0, tzinfo=timezone.utc)

        res_valid = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 365, "encrypted": False},
            exception_id="EXC-EXP-ISO",
            evaluation_time=before_iso,
        )
        self.assertTrue(res_valid["compliant"])
        self.assertEqual(res_valid["status"], "APPROVED_WITH_EXCEPTION")
        self.assertTrue(res_valid["has_exception"])

        res_expired_iso = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 365, "encrypted": False},
            exception_id="EXC-EXP-ISO",
            evaluation_time=at_iso,
        )
        self.assertFalse(res_expired_iso["compliant"])
        self.assertEqual(res_expired_iso["status"], "REJECTED")
        self.assertFalse(res_expired_iso["has_exception"])
        self.assertIn("expired", res_expired_iso["exception_note"].lower())

        # Date-only expiration stays valid through end of UTC day and expires the next day
        res_date_valid = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 365, "encrypted": False},
            exception_id="EXC-EXP-DATE",
            evaluation_time=end_of_date,
        )
        self.assertTrue(res_date_valid["compliant"])
        self.assertTrue(res_date_valid["has_exception"])

        res_date_expired = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 365, "encrypted": False},
            exception_id="EXC-EXP-DATE",
            evaluation_time=after_date,
        )
        self.assertFalse(res_date_expired["compliant"])
        self.assertFalse(res_date_expired["has_exception"])
        self.assertIn("expired", res_date_expired["exception_note"].lower())

    def test_exception_registration_validation_and_revocation(self):
        with self.assertRaises(ValueError):
            self.handler.register_exception(
                policy_type="UNKNOWN_POLICY",
                exception_id="EXC-BAD-1",
                justification="Invalid policy",
                approved_by="Lead",
            )
        with self.assertRaises(ValueError):
            self.handler.register_exception(
                policy_type="DATA_RETENTION",
                exception_id="EXC-BAD-2",
                justification="Bad timestamp",
                approved_by="Lead",
                expires_at="not-a-timestamp",
            )
        with self.assertRaises(ValueError):
            self.handler.register_exception(
                policy_type="DATA_RETENTION",
                exception_id="   ",
                justification="Missing ID",
                approved_by="Lead",
            )
        with self.assertRaises(ValueError):
            self.handler.revoke_exception("EXC-DOES-NOT-EXIST")

        self.handler.register_exception(
            policy_type=" data_retention ",
            exception_id="EXC-REVOKE-1",
            justification="Temporary waiver",
            approved_by="CISO",
        )
        self.handler.revoke_exception("EXC-REVOKE-1", revoked_by="CISO", reason="Migration finished")
        res = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 365, "encrypted": False},
            exception_id="EXC-REVOKE-1",
        )
        self.assertFalse(res["compliant"])
        self.assertFalse(res["has_exception"])
        self.assertIn("revoked", res["exception_note"].lower())

    def test_exception_policy_mismatch_unknown_and_corrupted_timestamp_fail_closed(self):
        self.handler.register_exception(
            policy_type="DATA_RETENTION",
            exception_id="EXC-DR-ONLY",
            justification="Retention only",
            approved_by="SecOps",
        )

        res_wrong_policy = self.handler.evaluate_compliance(
            "ACCESS_CONTROL",
            {"mfa_enabled": False},
            exception_id="EXC-DR-ONLY",
        )
        self.assertFalse(res_wrong_policy["compliant"])
        self.assertFalse(res_wrong_policy["has_exception"])
        self.assertIn("DATA_RETENTION", res_wrong_policy["exception_note"])

        res_unknown = self.handler.evaluate_compliance(
            "ACCESS_CONTROL",
            {"mfa_enabled": False},
            exception_id="EXC-MISSING",
        )
        self.assertFalse(res_unknown["compliant"])
        self.assertFalse(res_unknown["has_exception"])
        self.assertIn("not found", res_unknown["exception_note"].lower())

        # Corrupted in-memory expiration timestamp must fail closed
        self.handler.active_exceptions["EXC-DR-ONLY"]["expires_at"] = "corrupted-date"
        res_corrupt = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 365, "encrypted": False},
            exception_id="EXC-DR-ONLY",
        )
        self.assertFalse(res_corrupt["compliant"])
        self.assertFalse(res_corrupt["has_exception"])
        self.assertIn("invalid expiration", res_corrupt["exception_note"].lower())

    def test_exception_scope_matching_and_bedrock_forwarding(self):
        self.handler.register_exception(
            policy_type="AI_MODEL_USAGE",
            exception_id="EXC-AI-SANDBOX",
            justification="Allow experimental model in non-prod sandbox only",
            approved_by="AI Governance Board",
            expires_at="2027-01-01T00:00:00Z",
            scope={
                "environment": ["dev", "sandbox"],
                "model_id": "meta.llama3-70b-instruct-v1:0",
                "pii_filtering_enabled": False,
            },
        )

        # Matching scope in direct evaluation
        res_match = self.handler.evaluate_compliance(
            "AI_MODEL_USAGE",
            {
                "environment": "Sandbox",
                "model_id": "meta.llama3-70b-instruct-v1:0",
                "pii_filtering_enabled": False,
            },
            exception_id="EXC-AI-SANDBOX",
            evaluation_time=datetime(2026, 12, 1, tzinfo=timezone.utc),
        )
        self.assertTrue(res_match["compliant"])
        self.assertEqual(res_match["status"], "APPROVED_WITH_EXCEPTION")
        self.assertTrue(res_match["has_exception"])

        # Scope mismatch (production environment) must reject
        res_prod = self.handler.evaluate_compliance(
            "AI_MODEL_USAGE",
            {
                "environment": "production",
                "model_id": "meta.llama3-70b-instruct-v1:0",
                "pii_filtering_enabled": False,
            },
            exception_id="EXC-AI-SANDBOX",
            evaluation_time=datetime(2026, 12, 1, tzinfo=timezone.utc),
        )
        self.assertFalse(res_prod["compliant"])
        self.assertFalse(res_prod["has_exception"])
        self.assertIn("scope mismatch", res_prod["exception_note"].lower())

        # Missing required scope parameter must reject
        res_missing_scope = self.handler.evaluate_compliance(
            "AI_MODEL_USAGE",
            {
                "model_id": "meta.llama3-70b-instruct-v1:0",
                "pii_filtering_enabled": False,
            },
            exception_id="EXC-AI-SANDBOX",
            evaluation_time=datetime(2026, 12, 1, tzinfo=timezone.utc),
        )
        self.assertFalse(res_missing_scope["compliant"])
        self.assertFalse(res_missing_scope["has_exception"])
        self.assertIn("missing required scope parameter", res_missing_scope["exception_note"].lower())

        # End-to-end Bedrock event scope enforcement
        self.handler.register_exception(
            policy_type="INFRASTRUCTURE_SECURITY",
            exception_id="EXC-S3-LEGACY",
            justification="Legacy static site bucket pending CloudFront cutover",
            approved_by="Cloud Security",
            scope={"resource_id": "legacy-static-bucket", "allow_public_s3": True},
        )
        matching_event = {
            "actionGroup": "PolicyActions",
            "apiPath": "/evaluate",
            "httpMethod": "POST",
            "parameters": [
                {"name": "policy_type", "type": "string", "value": "INFRASTRUCTURE_SECURITY"},
                {"name": "resource_id", "type": "string", "value": "legacy-static-bucket"},
                {"name": "allow_public_s3", "type": "boolean", "value": "true"},
                {"name": "tls_version", "type": "number", "value": "1.2"},
                {"name": "use_vpc_endpoint", "type": "boolean", "value": "true"},
                {"name": "exception_id", "type": "string", "value": "EXC-S3-LEGACY"},
            ],
        }
        matched_body = json.loads(
            self.handler.handle_bedrock_event(matching_event)["response"]["responseBody"]["application/json"]["body"]
        )
        self.assertTrue(matched_body["compliant"])
        self.assertEqual(matched_body["status"], "APPROVED_WITH_EXCEPTION")

        mismatched_event = {
            "actionGroup": "PolicyActions",
            "apiPath": "/evaluate",
            "httpMethod": "POST",
            "parameters": [
                {"name": "policy_type", "type": "string", "value": "INFRASTRUCTURE_SECURITY"},
                {"name": "resource_id", "type": "string", "value": "customer-pii-bucket"},
                {"name": "allow_public_s3", "type": "boolean", "value": "true"},
                {"name": "tls_version", "type": "number", "value": "1.2"},
                {"name": "use_vpc_endpoint", "type": "boolean", "value": "true"},
                {"name": "exception_id", "type": "string", "value": "EXC-S3-LEGACY"},
            ],
        }
        mismatched_body = json.loads(
            self.handler.handle_bedrock_event(mismatched_event)["response"]["responseBody"]["application/json"]["body"]
        )
        self.assertFalse(mismatched_body["compliant"])
        self.assertEqual(mismatched_body["status"], "REJECTED")
        self.assertIn("scope mismatch", mismatched_body["exception_note"].lower())

    def test_multi_policy_audit_respects_exception_expiration_and_unknown_domains(self):
        self.handler.register_exception(
            policy_type="DATA_RETENTION",
            exception_id="EXC-AUDIT-EXP",
            justification="Short-lived waiver",
            approved_by="Security Lead",
            expires_at="2026-05-01T00:00:00Z",
        )
        report = self.handler.evaluate_multi_policy_audit(
            {
                "DATA_RETENTION": {
                    "retention_days": 365,
                    "encrypted": False,
                    "exception_id": "EXC-AUDIT-EXP",
                },
                "UNKNOWN_DOMAIN": None,
            },
            evaluation_time=datetime(2026, 5, 2, tzinfo=timezone.utc),
        )
        self.assertEqual(report["total_domains_audited"], 2)
        self.assertEqual(report["compliant_domains"], 0)
        self.assertEqual(report["overall_status"], "ACTION_REQUIRED")
        self.assertFalse(report["domain_results"]["DATA_RETENTION"]["has_exception"])
        self.assertEqual(report["total_violations"], 3)

    def test_blank_boolean_strings_fail_closed(self):
        # Empty string must not be coerced to False and bypass allow_public_s3
        res_s3 = self.handler.evaluate_compliance(
            "INFRASTRUCTURE_SECURITY",
            {"allow_public_s3": "", "tls_version": 1.3, "use_vpc_endpoint": True},
        )
        self.assertFalse(res_s3["compliant"])
        self.assertEqual(res_s3["status"], "REJECTED")
        self.assertEqual(len(res_s3["violations"]), 1)
        self.assertIn("allow_public_s3", res_s3["violations"][0])

        # Bedrock event with blank boolean string also rejects
        event = {
            "actionGroup": "PolicyActions",
            "apiPath": "/evaluate",
            "httpMethod": "POST",
            "parameters": [
                {"name": "policy_type", "type": "string", "value": "INFRASTRUCTURE_SECURITY"},
                {"name": "allow_public_s3", "type": "boolean", "value": ""},
                {"name": "tls_version", "type": "number", "value": "1.3"},
                {"name": "use_vpc_endpoint", "type": "boolean", "value": "true"},
            ],
        }
        body = json.loads(
            self.handler.handle_bedrock_event(event)["response"]["responseBody"]["application/json"]["body"]
        )
        self.assertFalse(body["compliant"])
        self.assertEqual(body["status"], "REJECTED")

    def test_catalog_rules_enforced_for_classification_session_timeout_and_least_privilege(self):
        # DATA_RETENTION classification check
        res_class_ok = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 30, "encrypted": True, "classification": " internal "},
        )
        self.assertTrue(res_class_ok["compliant"])
        self.assertEqual(res_class_ok["status"], "APPROVED")

        for bad_class in ("PUBLIC", "", None, 123):
            res_class_bad = self.handler.evaluate_compliance(
                "DATA_RETENTION",
                {"retention_days": 30, "encrypted": True, "classification": bad_class},
            )
            self.assertFalse(res_class_bad["compliant"])
            self.assertEqual(len(res_class_bad["violations"]), 1)
            self.assertIn("classification", res_class_bad["violations"][0].lower())

        # ACCESS_CONTROL session_timeout_minutes and least_privilege_enforced checks
        res_ac_ok = self.handler.evaluate_compliance(
            "ACCESS_CONTROL",
            {"mfa_enabled": True, "session_timeout_minutes": 15, "least_privilege_enforced": True},
        )
        self.assertTrue(res_ac_ok["compliant"])

        for bad_timeout in (0, -5, 16, 120, "never", None):
            res_timeout_bad = self.handler.evaluate_compliance(
                "ACCESS_CONTROL",
                {"mfa_enabled": True, "session_timeout_minutes": bad_timeout},
            )
            self.assertFalse(res_timeout_bad["compliant"])
            self.assertEqual(len(res_timeout_bad["violations"]), 1)

        res_lp_bad = self.handler.evaluate_compliance(
            "ACCESS_CONTROL",
            {"mfa_enabled": True, "least_privilege_enforced": "false"},
        )
        self.assertFalse(res_lp_bad["compliant"])
        self.assertEqual(len(res_lp_bad["violations"]), 1)
        self.assertIn("least privilege", res_lp_bad["violations"][0].lower())

        # AI_MODEL_USAGE trims whitespace on valid model_id and rejects non-strings
        res_ai_ok = self.handler.evaluate_compliance(
            "AI_MODEL_USAGE",
            {"model_id": " anthropic.claude-3-sonnet-20240229-v1:0 ", "pii_filtering_enabled": True},
        )
        self.assertTrue(res_ai_ok["compliant"])

        res_ai_bad = self.handler.evaluate_compliance(
            "AI_MODEL_USAGE",
            {"model_id": ["anthropic.claude-3-sonnet-20240229-v1:0"], "pii_filtering_enabled": True},
        )
        self.assertFalse(res_ai_bad["compliant"])

    def test_exception_scope_key_normalization_and_symmetric_coerced_matching(self):
        with self.assertRaises(ValueError):
            self.handler.register_exception(
                policy_type="DATA_RETENTION",
                exception_id="EXC-DUP-SCOPE",
                justification="Duplicate keys after strip",
                approved_by="SecOps",
                scope={"env": "dev", " env ": "prod"},
            )

        # Stringified scope values match Bedrock-coerced bool/float parameters
        self.handler.register_exception(
            policy_type="INFRASTRUCTURE_SECURITY",
            exception_id="EXC-STR-SCOPE",
            justification="Legacy endpoint migration",
            approved_by="Cloud Security",
            scope={" environment ": "sandbox", "allow_public_s3": "true", "tls_version": "1.1"},
        )
        event = {
            "actionGroup": "PolicyActions",
            "apiPath": "/evaluate",
            "httpMethod": "POST",
            "parameters": [
                {"name": "policy_type", "type": "string", "value": "INFRASTRUCTURE_SECURITY"},
                {"name": "environment", "type": "string", "value": "Sandbox"},
                {"name": "allow_public_s3", "type": "boolean", "value": "true"},
                {"name": "tls_version", "type": "number", "value": "1.1"},
                {"name": "use_vpc_endpoint", "type": "boolean", "value": "true"},
                {"name": "exception_id", "type": "string", "value": "EXC-STR-SCOPE"},
            ],
        }
        body = json.loads(
            self.handler.handle_bedrock_event(event)["response"]["responseBody"]["application/json"]["body"]
        )
        self.assertTrue(body["compliant"])
        self.assertEqual(body["status"], "APPROVED_WITH_EXCEPTION")

        # Numeric string "1" in scope must not falsely match boolean True
        self.handler.register_exception(
            policy_type="ACCESS_CONTROL",
            exception_id="EXC-BOOL-STRICT",
            justification="Strict type check",
            approved_by="SecOps",
            scope={"tier": "1"},
        )
        res_strict = self.handler.evaluate_compliance(
            "ACCESS_CONTROL",
            {"mfa_enabled": False, "tier": True},
            exception_id="EXC-BOOL-STRICT",
        )
        self.assertFalse(res_strict["compliant"])
        self.assertFalse(res_strict["has_exception"])

    def test_multi_policy_audit_empty_duplicates_and_waived_exceptions(self):
        # Empty audit must NOT report COMPLIANT
        empty_report = self.handler.evaluate_multi_policy_audit({})
        self.assertEqual(empty_report["total_domains_audited"], 0)
        self.assertEqual(empty_report["compliance_score_pct"], 0.0)
        self.assertEqual(empty_report["overall_status"], "ACTION_REQUIRED")

        with self.assertRaises(ValueError):
            self.handler.evaluate_multi_policy_audit(None)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            self.handler.evaluate_multi_policy_audit(
                {
                    "data_retention": {"retention_days": 30, "encrypted": True},
                    "DATA_RETENTION": {"retention_days": 30, "encrypted": True},
                }
            )

        # Active exception should move waived violations out of remediation_items
        self.handler.register_exception(
            policy_type="DATA_RETENTION",
            exception_id="EXC-WAIVED-1",
            justification="Approved migration window",
            approved_by="CISO",
        )
        report = self.handler.evaluate_multi_policy_audit(
            {
                "DATA_RETENTION": {
                    "retention_days": 180,
                    "encrypted": False,
                    "exception_id": "EXC-WAIVED-1",
                },
                "ACCESS_CONTROL": {"mfa_enabled": True},
            }
        )
        self.assertEqual(report["overall_status"], "COMPLIANT")
        self.assertEqual(report["compliance_score_pct"], 100.0)
        self.assertEqual(report["total_violations"], 0)
        self.assertEqual(report["remediation_items"], [])
        self.assertEqual(report["waived_violations"], 2)
        self.assertEqual(len(report["waived_items"]), 2)

    def test_bedrock_event_malformed_payloads_and_explicit_blank_policy_type(self):
        # Non-dict event returns 400 cleanly
        resp_non_dict = self.handler.handle_bedrock_event(None)  # type: ignore[arg-type]
        self.assertEqual(resp_non_dict["response"]["httpStatusCode"], 400)
        body_non_dict = json.loads(resp_non_dict["response"]["responseBody"]["application/json"]["body"])
        self.assertFalse(body_non_dict["compliant"])
        self.assertIn("Malformed Bedrock event", body_non_dict["reason"])

        # Malformed parameters / requestBody shapes return 400 cleanly
        for bad_event in (
            {"parameters": "not-a-list"},
            {"requestBody": "not-an-object"},
            {"requestBody": {"content": "not-an-object"}},
            {"requestBody": {"content": {"application/json": "not-an-object"}}},
            {"requestBody": {"content": {"application/json": {"properties": "not-a-list"}}}},
        ):
            resp = self.handler.handle_bedrock_event(bad_event)
            self.assertEqual(resp["response"]["httpStatusCode"], 400)
            body = json.loads(resp["response"]["responseBody"]["application/json"]["body"])
            self.assertIn("Malformed Bedrock event", body["reason"])

        # Explicit empty policy_type must return 400 instead of silently defaulting to DATA_RETENTION
        explicit_blank_event = {
            "actionGroup": "PolicyActions",
            "apiPath": "/evaluate",
            "httpMethod": "POST",
            "parameters": [
                {"name": "policy_type", "type": "string", "value": "   "},
                {"name": "retention_days", "type": "integer", "value": "30"},
                {"name": "encrypted", "type": "boolean", "value": "true"},
            ],
        }
        resp_blank = self.handler.handle_bedrock_event(explicit_blank_event)
        self.assertEqual(resp_blank["response"]["httpStatusCode"], 400)

        # Omitted policy_type still defaults to DATA_RETENTION, and whitespace in param name is trimmed
        omitted_event = {
            "actionGroup": "PolicyActions",
            "apiPath": "/evaluate",
            "httpMethod": "POST",
            "parameters": [
                {"name": " retention_days ", "type": "integer", "value": "30"},
                {"name": "encrypted", "type": "boolean", "value": "true"},
                {"name": "   ", "type": "string", "value": "ignored"},
                {"name": 123, "type": "string", "value": "ignored"},
            ],
        }
        resp_omitted = self.handler.handle_bedrock_event(omitted_event)
        self.assertEqual(resp_omitted["response"]["httpStatusCode"], 200)
        body_omitted = json.loads(resp_omitted["response"]["responseBody"]["application/json"]["body"])
        self.assertTrue(body_omitted["compliant"])

    def test_ai_model_usage_enforces_catalog_approved_providers_and_models(self):
        # Restricting approved_providers must reject an otherwise listed model.
        self.handler.policy_catalog["AI_MODEL_USAGE"]["approved_providers"] = [
            "anthropic"
        ]
        res_disallowed_provider = self.handler.evaluate_compliance(
            "AI_MODEL_USAGE",
            {
                "model_id": "amazon.titan-text-express-v1",
                "pii_filtering_enabled": True,
            },
        )
        self.assertFalse(res_disallowed_provider["compliant"])
        self.assertEqual(res_disallowed_provider["status"], "REJECTED")
        self.assertEqual(len(res_disallowed_provider["violations"]), 1)
        self.assertIn("provider", res_disallowed_provider["violations"][0].lower())

        # Empty approved_providers fails closed.
        self.handler.policy_catalog["AI_MODEL_USAGE"]["approved_providers"] = []
        res_empty_providers = self.handler.evaluate_compliance(
            "AI_MODEL_USAGE",
            {
                "model_id": "anthropic.claude-3-sonnet-20240229-v1:0",
                "pii_filtering_enabled": True,
            },
        )
        self.assertFalse(res_empty_providers["compliant"])

        # Custom catalog approved_models works when provider is approved.
        self.handler.policy_catalog["AI_MODEL_USAGE"]["approved_providers"] = [
            "anthropic"
        ]
        self.handler.policy_catalog["AI_MODEL_USAGE"]["approved_models"] = [
            "anthropic.claude-3-5-sonnet-20240620-v1:0"
        ]
        res_custom_ok = self.handler.evaluate_compliance(
            "AI_MODEL_USAGE",
            {
                "model_id": "anthropic.claude-3-5-sonnet-20240620-v1:0",
                "pii_filtering_enabled": True,
            },
        )
        self.assertTrue(res_custom_ok["compliant"])

        res_old_model = self.handler.evaluate_compliance(
            "AI_MODEL_USAGE",
            {
                "model_id": "anthropic.claude-3-sonnet-20240229-v1:0",
                "pii_filtering_enabled": True,
            },
        )
        self.assertFalse(res_old_model["compliant"])

    def test_empty_scope_dict_rejected_and_bool_word_scope_is_symmetric(self):
        with self.assertRaises(ValueError):
            self.handler.register_exception(
                policy_type="DATA_RETENTION",
                exception_id="EXC-EMPTY-SCOPE",
                justification="Must not silently become unscoped",
                approved_by="SecOps",
                scope={},
            )

        # Boolean words ('yes'/'no'/'on'/'off') match booleans symmetrically.
        self.handler.register_exception(
            policy_type="ACCESS_CONTROL",
            exception_id="EXC-BOOL-WORDS",
            justification="Test symmetric boolean scope matching",
            approved_by="SecOps",
            scope={"allow_legacy_auth": "yes", "mfa_enabled": "off"},
        )
        res_match = self.handler.evaluate_compliance(
            "ACCESS_CONTROL",
            {"allow_legacy_auth": True, "mfa_enabled": False},
            exception_id="EXC-BOOL-WORDS",
        )
        self.assertTrue(res_match["compliant"])
        self.assertEqual(res_match["status"], "APPROVED_WITH_EXCEPTION")

        # Numeric string '0' still must not match boolean False.
        self.handler.register_exception(
            policy_type="ACCESS_CONTROL",
            exception_id="EXC-ZERO-STRICT",
            justification="Strict type check for zero",
            approved_by="SecOps",
            scope={"tier": "0"},
        )
        res_zero = self.handler.evaluate_compliance(
            "ACCESS_CONTROL",
            {"mfa_enabled": False, "tier": False},
            exception_id="EXC-ZERO-STRICT",
        )
        self.assertFalse(res_zero["compliant"])
        self.assertFalse(res_zero["has_exception"])

    def test_data_retention_classification_catalog_case_normalization(self):
        self.handler.policy_catalog["DATA_RETENTION"]["classification"] = [
            "confidential",
            "Restricted",
        ]
        res_ok = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 30, "encrypted": True, "classification": "CONFIDENTIAL"},
        )
        self.assertTrue(res_ok["compliant"])
        self.assertEqual(res_ok["status"], "APPROVED")

        res_bad = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 30, "encrypted": True, "classification": "INTERNAL"},
        )
        self.assertFalse(res_bad["compliant"])

    def test_oversized_integer_and_large_int_scope_precision_handled_safely(self):
        # Huge integer in float-backed rules must violate, not raise OverflowError.
        res_tls = self.handler.evaluate_compliance(
            "INFRASTRUCTURE_SECURITY",
            {
                "allow_public_s3": False,
                "tls_version": 10**500,
                "use_vpc_endpoint": True,
            },
        )
        self.assertFalse(res_tls["compliant"])
        self.assertEqual(res_tls["status"], "REJECTED")
        self.assertEqual(len(res_tls["violations"]), 1)

        res_timeout = self.handler.evaluate_compliance(
            "ACCESS_CONTROL",
            {"mfa_enabled": True, "session_timeout_minutes": 10**500},
        )
        self.assertFalse(res_timeout["compliant"])
        self.assertEqual(len(res_timeout["violations"]), 1)

        res_retention_huge = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 10**5000, "encrypted": True},
        )
        self.assertFalse(res_retention_huge["compliant"])
        self.assertEqual(len(res_retention_huge["violations"]), 1)

        res_ai_huge = self.handler.evaluate_compliance(
            "AI_MODEL_USAGE",
            {"model_id": 10**5000, "pii_filtering_enabled": True},
        )
        self.assertFalse(res_ai_huge["compliant"])
        self.assertEqual(len(res_ai_huge["violations"]), 1)

        # Bedrock event with >4300-digit integer must not crash logging or coercion.
        huge_event = {
            "actionGroup": "PolicyActions",
            "apiPath": "/evaluate",
            "httpMethod": "POST",
            "parameters": [
                {
                    "name": "policy_type",
                    "type": "string",
                    "value": "INFRASTRUCTURE_SECURITY",
                },
                {"name": "allow_public_s3", "type": "boolean", "value": "false"},
                {"name": "tls_version", "type": "number", "value": 10**5000},
                {"name": "use_vpc_endpoint", "type": "boolean", "value": "true"},
            ],
        }
        huge_resp = self.handler.handle_bedrock_event(huge_event)
        self.assertEqual(huge_resp["response"]["httpStatusCode"], 200)
        huge_body = json.loads(
            huge_resp["response"]["responseBody"]["application/json"]["body"]
        )
        self.assertFalse(huge_body["compliant"])
        self.assertEqual(len(huge_body["violations"]), 1)

        # Large integer scope constraints must match without float precision loss.
        self.handler.register_exception(
            policy_type="ACCESS_CONTROL",
            exception_id="EXC-BIG-INT",
            justification="Exact account ID matching",
            approved_by="SecOps",
            scope={"account_id": 10**20},
        )
        res_exact = self.handler.evaluate_compliance(
            "ACCESS_CONTROL",
            {"mfa_enabled": False, "account_id": 10**20},
            exception_id="EXC-BIG-INT",
        )
        self.assertTrue(res_exact["compliant"])
        self.assertTrue(res_exact["has_exception"])

        res_off_by_one = self.handler.evaluate_compliance(
            "ACCESS_CONTROL",
            {"mfa_enabled": False, "account_id": 10**20 + 1},
            exception_id="EXC-BIG-INT",
        )
        self.assertFalse(res_off_by_one["compliant"])
        self.assertFalse(res_off_by_one["has_exception"])

        # Overflow in scope matching must fail closed without OverflowError.
        self.handler.register_exception(
            policy_type="INFRASTRUCTURE_SECURITY",
            exception_id="EXC-OVERFLOW-SCOPE",
            justification="Overflow guard test",
            approved_by="SecOps",
            scope={"tls_version": 10**500},
        )
        res_scope_overflow = self.handler.evaluate_compliance(
            "INFRASTRUCTURE_SECURITY",
            {"allow_public_s3": False, "tls_version": 1.1, "use_vpc_endpoint": True},
            exception_id="EXC-OVERFLOW-SCOPE",
        )
        self.assertFalse(res_scope_overflow["compliant"])
        self.assertFalse(res_scope_overflow["has_exception"])

    def test_non_dict_parameters_and_non_string_exception_id_fail_closed(self):
        # Relaxing default rule must not allow non-dict parameters to pass as {}.
        self.handler.policy_catalog["DATA_RETENTION"]["encryption_required"] = False
        res_bad_params = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            "not-a-dict",  # type: ignore[arg-type]
        )
        self.assertFalse(res_bad_params["compliant"])
        self.assertEqual(res_bad_params["status"], "REJECTED")
        self.assertEqual(len(res_bad_params["violations"]), 1)
        self.assertIn("dictionary", res_bad_params["violations"][0].lower())

        audit_report = self.handler.evaluate_multi_policy_audit(
            {"DATA_RETENTION": None}  # type: ignore[dict-item]
        )
        self.assertEqual(audit_report["compliant_domains"], 0)
        self.assertEqual(audit_report["overall_status"], "ACTION_REQUIRED")
        self.assertEqual(audit_report["total_violations"], 1)

        res_bad_exc = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 365, "encrypted": False},
            exception_id=123,  # type: ignore[arg-type]
        )
        self.assertFalse(res_bad_exc["compliant"])
        self.assertFalse(res_bad_exc["has_exception"])
        self.assertIn("must be a string", res_bad_exc["exception_note"])

    def test_scope_defensive_copy_compact_date_and_none_approved_models(self):
        envs = ["dev", "sandbox"]
        self.handler.register_exception(
            policy_type="DATA_RETENTION",
            exception_id="EXC-COMPACT-DATE",
            justification="Compact date and immutable scope test",
            approved_by="SecOps",
            expires_at="20260601",
            scope={"environment": envs},
        )
        # Mutating caller's list must not broaden registered exception scope.
        envs.append("production")

        res_prod = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 365, "encrypted": False, "environment": "production"},
            exception_id="EXC-COMPACT-DATE",
            evaluation_time=datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc),
        )
        self.assertFalse(res_prod["compliant"])
        self.assertFalse(res_prod["has_exception"])

        # Compact YYYYMMDD remains valid through end of UTC day even in offset timezone.
        ist = timezone(timedelta(hours=5, minutes=30))
        still_same_utc_day = datetime(2026, 6, 2, 4, 0, tzinfo=ist)  # 22:30 UTC Jun 1
        next_utc_day = datetime(2026, 6, 2, 6, 0, tzinfo=ist)  # 00:30 UTC Jun 2

        res_valid = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 365, "encrypted": False, "environment": "dev"},
            exception_id="EXC-COMPACT-DATE",
            evaluation_time=still_same_utc_day,
        )
        self.assertTrue(res_valid["compliant"])
        self.assertTrue(res_valid["has_exception"])

        res_expired = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 365, "encrypted": False, "environment": "dev"},
            exception_id="EXC-COMPACT-DATE",
            evaluation_time=next_utc_day,
        )
        self.assertFalse(res_expired["compliant"])
        self.assertFalse(res_expired["has_exception"])
        self.assertIn("expired", res_expired["exception_note"].lower())

        # None approved_models in catalog must fail closed instead of raising TypeError.
        self.handler.policy_catalog["AI_MODEL_USAGE"]["approved_models"] = None
        res_none_models = self.handler.evaluate_compliance(
            "AI_MODEL_USAGE",
            {
                "model_id": "anthropic.claude-3-sonnet-20240229-v1:0",
                "pii_filtering_enabled": True,
            },
        )
        self.assertFalse(res_none_models["compliant"])
        self.assertEqual(res_none_models["status"], "REJECTED")

    def test_exception_records_returned_by_register_and_revoke_are_isolated(self):
        registered = self.handler.register_exception(
            policy_type="DATA_RETENTION",
            exception_id="EXC-IMMUTABLE-RET",
            justification="Sandbox migration",
            approved_by="CISO",
            expires_at="2026-06-01T00:00:00Z",
            scope={"environment": ["dev"]},
        )
        registered["scope"]["environment"].append("production")
        registered["expires_at"] = None

        res_prod = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 365, "encrypted": False, "environment": "production"},
            exception_id="EXC-IMMUTABLE-RET",
            evaluation_time=datetime(2026, 5, 1, tzinfo=timezone.utc),
        )
        self.assertFalse(res_prod["compliant"])
        self.assertFalse(res_prod["has_exception"])

        res_expired = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 365, "encrypted": False, "environment": "dev"},
            exception_id="EXC-IMMUTABLE-RET",
            evaluation_time=datetime(2026, 6, 2, tzinfo=timezone.utc),
        )
        self.assertFalse(res_expired["compliant"])
        self.assertFalse(res_expired["has_exception"])
        self.assertIn("expired", res_expired["exception_note"].lower())

        revoked = self.handler.revoke_exception("EXC-IMMUTABLE-RET", revoked_by="CISO")
        revoked["active"] = True

        res_after_revoke = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 365, "encrypted": False, "environment": "dev"},
            exception_id="EXC-IMMUTABLE-RET",
            evaluation_time=datetime(2026, 5, 1, tzinfo=timezone.utc),
        )
        self.assertFalse(res_after_revoke["compliant"])
        self.assertFalse(res_after_revoke["has_exception"])
        self.assertIn("revoked", res_after_revoke["exception_note"].lower())

    def test_scope_matching_exact_string_numbers_and_symmetric_bool_words(self):
        # Stringified large integers must not lose precision against int scope values.
        self.handler.register_exception(
            policy_type="ACCESS_CONTROL",
            exception_id="EXC-STR-BIG-INT",
            justification="Exact stringified account ID",
            approved_by="SecOps",
            scope={"account_id": 10**20},
        )
        res_exact_str = self.handler.evaluate_compliance(
            "ACCESS_CONTROL",
            {"mfa_enabled": False, "account_id": str(10**20)},
            exception_id="EXC-STR-BIG-INT",
        )
        self.assertTrue(res_exact_str["compliant"])
        self.assertTrue(res_exact_str["has_exception"])

        res_off_by_one_str = self.handler.evaluate_compliance(
            "ACCESS_CONTROL",
            {"mfa_enabled": False, "account_id": str(10**20 + 1)},
            exception_id="EXC-STR-BIG-INT",
        )
        self.assertFalse(res_off_by_one_str["compliant"])
        self.assertFalse(res_off_by_one_str["has_exception"])

        # Reverse direction: string scope vs int parameter and oversized exact ints.
        self.handler.register_exception(
            policy_type="ACCESS_CONTROL",
            exception_id="EXC-INT-VS-STR-SCOPE",
            justification="Reverse precision check",
            approved_by="SecOps",
            scope={"account_id": str(10**20), "tenant_id": 10**500},
        )
        res_reverse_ok = self.handler.evaluate_compliance(
            "ACCESS_CONTROL",
            {"mfa_enabled": False, "account_id": 10**20, "tenant_id": str(10**500)},
            exception_id="EXC-INT-VS-STR-SCOPE",
        )
        self.assertTrue(res_reverse_ok["compliant"])

        res_reverse_bad = self.handler.evaluate_compliance(
            "ACCESS_CONTROL",
            {"mfa_enabled": False, "account_id": 10**20 + 1, "tenant_id": str(10**500)},
            exception_id="EXC-INT-VS-STR-SCOPE",
        )
        self.assertFalse(res_reverse_bad["compliant"])

        # Exact decimal matching rejects sub-ULP float rounding and non-finite strings.
        self.handler.register_exception(
            policy_type="INFRASTRUCTURE_SECURITY",
            exception_id="EXC-EXACT-DEC",
            justification="Exact TLS decimal scope",
            approved_by="Cloud Security",
            scope={"tls_version": "1.2"},
        )
        res_dec_ok = self.handler.evaluate_compliance(
            "INFRASTRUCTURE_SECURITY",
            {"allow_public_s3": True, "tls_version": 1.2, "use_vpc_endpoint": True},
            exception_id="EXC-EXACT-DEC",
        )
        self.assertTrue(res_dec_ok["compliant"])

        for bad_tls in ("1.20000000000000001", "nan", "sNaN", "inf", ""):
            res_dec_bad = self.handler.evaluate_compliance(
                "INFRASTRUCTURE_SECURITY",
                {"allow_public_s3": True, "tls_version": bad_tls, "use_vpc_endpoint": True},
                exception_id="EXC-EXACT-DEC",
            )
            self.assertFalse(res_dec_bad["compliant"])
            self.assertFalse(res_dec_bad["has_exception"])

        # Numeric strings '1'/'0' must NOT match bool True/False in either direction.
        self.handler.register_exception(
            policy_type="ACCESS_CONTROL",
            exception_id="EXC-BOOL-NO-DIGITS",
            justification="Symmetric boolean-word scope",
            approved_by="SecOps",
            scope={"flag_on": True, "flag_off": False},
        )
        res_digits_rejected = self.handler.evaluate_compliance(
            "ACCESS_CONTROL",
            {"mfa_enabled": False, "flag_on": "1", "flag_off": "0"},
            exception_id="EXC-BOOL-NO-DIGITS",
        )
        self.assertFalse(res_digits_rejected["compliant"])
        self.assertFalse(res_digits_rejected["has_exception"])

        res_words_accepted = self.handler.evaluate_compliance(
            "ACCESS_CONTROL",
            {"mfa_enabled": False, "flag_on": "yes", "flag_off": "off"},
            exception_id="EXC-BOOL-NO-DIGITS",
        )
        self.assertTrue(res_words_accepted["compliant"])
        self.assertTrue(res_words_accepted["has_exception"])

    def test_non_collection_catalog_classification_and_approved_providers_fail_closed(self):
        # Bare string classification must not match individual characters.
        self.handler.policy_catalog["DATA_RETENTION"]["classification"] = "INTERNAL"
        for candidate in ("N", "INTERNAL"):
            res = self.handler.evaluate_compliance(
                "DATA_RETENTION",
                {"retention_days": 30, "encrypted": True, "classification": candidate},
            )
            self.assertFalse(res["compliant"])
            self.assertEqual(res["status"], "REJECTED")

        # Non-iterable classification values must fail closed instead of raising TypeError.
        for bad_catalog in (None, 123):
            self.handler.policy_catalog["DATA_RETENTION"]["classification"] = bad_catalog
            res = self.handler.evaluate_compliance(
                "DATA_RETENTION",
                {"retention_days": 30, "encrypted": True, "classification": "INTERNAL"},
            )
            self.assertFalse(res["compliant"])
            self.assertEqual(len(res["violations"]), 1)

        # Bare string or non-iterable approved_providers must fail closed cleanly.
        self.handler.policy_catalog["AI_MODEL_USAGE"]["approved_models"] = ["n.fake-model"]
        for bad_providers in ("anthropic", 123, 10**5000):
            self.handler.policy_catalog["AI_MODEL_USAGE"]["approved_providers"] = bad_providers
            res = self.handler.evaluate_compliance(
                "AI_MODEL_USAGE",
                {"model_id": "n.fake-model", "pii_filtering_enabled": True},
            )
            self.assertFalse(res["compliant"])
            self.assertEqual(res["status"], "REJECTED")
            self.assertEqual(len(res["violations"]), 1)

    def test_oversized_int_policy_type_exception_id_and_corrupted_expiry_fail_closed(self):
        huge = 10**5000
        res_policy = self.handler.evaluate_compliance(huge, {})  # type: ignore[arg-type]
        self.assertFalse(res_policy["compliant"])
        self.assertIn("Unknown policy category", res_policy["reason"])

        res_exc = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 365, "encrypted": False},
            exception_id=huge,  # type: ignore[arg-type]
        )
        self.assertFalse(res_exc["compliant"])
        self.assertFalse(res_exc["has_exception"])
        self.assertIn("must be a string", res_exc["exception_note"])

        self.handler.register_exception(
            policy_type="DATA_RETENTION",
            exception_id="EXC-HUGE-EXP",
            justification="Corrupted expiry guard",
            approved_by="SecOps",
        )
        self.handler.active_exceptions["EXC-HUGE-EXP"]["expires_at"] = huge
        res_corrupt = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 365, "encrypted": False},
            exception_id="EXC-HUGE-EXP",
        )
        self.assertFalse(res_corrupt["compliant"])
        self.assertFalse(res_corrupt["has_exception"])
        self.assertIn("invalid expiration", res_corrupt["exception_note"].lower())

        bedrock_huge_policy = {
            "actionGroup": "PolicyActions",
            "apiPath": "/evaluate",
            "httpMethod": "POST",
            "parameters": [
                {"name": "policy_type", "type": "string", "value": huge},
            ],
        }
        resp = self.handler.handle_bedrock_event(bedrock_huge_policy)
        self.assertEqual(resp["response"]["httpStatusCode"], 400)
        body = json.loads(resp["response"]["responseBody"]["application/json"]["body"])
        self.assertFalse(body["compliant"])
        self.assertIn("Unknown policy category", body["reason"])

        audit_report = self.handler.evaluate_multi_policy_audit(
            {huge: {"encrypted": True}}  # type: ignore[dict-item]
        )
        self.assertEqual(audit_report["compliant_domains"], 0)
        self.assertEqual(audit_report["overall_status"], "ACTION_REQUIRED")
        self.assertEqual(audit_report["total_violations"], 1)

    def test_exact_numeric_thresholds_prevent_sub_ulp_and_large_int_bypasses(self):
        # Sub-ULP TLS version below 1.2 must not round up to 1.2 and pass.
        res_tls_sub = self.handler.evaluate_compliance(
            "INFRASTRUCTURE_SECURITY",
            {
                "allow_public_s3": False,
                "tls_version": "1.19999999999999999",
                "use_vpc_endpoint": True,
            },
        )
        self.assertFalse(res_tls_sub["compliant"])
        self.assertEqual(res_tls_sub["status"], "REJECTED")
        self.assertEqual(len(res_tls_sub["violations"]), 1)
        self.assertIn("1.19999999999999999", res_tls_sub["violations"][0])

        res_tls_exact = self.handler.evaluate_compliance(
            "INFRASTRUCTURE_SECURITY",
            {
                "allow_public_s3": False,
                "tls_version": "1.20000000000000000",
                "use_vpc_endpoint": True,
            },
        )
        self.assertTrue(res_tls_exact["compliant"])

        # Sub-ULP session timeout above 15 must not round down to 15.0 and pass.
        res_timeout_sub = self.handler.evaluate_compliance(
            "ACCESS_CONTROL",
            {"mfa_enabled": True, "session_timeout_minutes": "15.0000000000000001"},
        )
        self.assertFalse(res_timeout_sub["compliant"])
        self.assertEqual(len(res_timeout_sub["violations"]), 1)
        self.assertIn("15.0000000000000001", res_timeout_sub["violations"][0])

        res_timeout_exact = self.handler.evaluate_compliance(
            "ACCESS_CONTROL",
            {"mfa_enabled": True, "session_timeout_minutes": "15.0000000000000000"},
        )
        self.assertTrue(res_timeout_exact["compliant"])

        # Negative underflow is rejected with exact label; out-of-range exp fails safe.
        res_neg_underflow = self.handler.evaluate_compliance(
            "ACCESS_CONTROL",
            {"mfa_enabled": True, "session_timeout_minutes": "-1e-400"},
        )
        self.assertFalse(res_neg_underflow["compliant"])
        self.assertIn("-1e-400", res_neg_underflow["violations"][0])

        res_pos_underflow = self.handler.evaluate_compliance(
            "ACCESS_CONTROL",
            {"mfa_enabled": True, "session_timeout_minutes": "1e-400"},
        )
        self.assertTrue(res_pos_underflow["compliant"])

        res_extreme_pos = self.handler.evaluate_compliance(
            "ACCESS_CONTROL",
            {"mfa_enabled": True, "session_timeout_minutes": "1.0e-1000000000000"},
        )
        self.assertTrue(res_extreme_pos["compliant"])

        res_extreme_neg = self.handler.evaluate_compliance(
            "ACCESS_CONTROL",
            {"mfa_enabled": True, "session_timeout_minutes": "-1.0e-1000000000000"},
        )
        self.assertFalse(res_extreme_neg["compliant"])
        self.assertIn("-1.0e-1000000000000", res_extreme_neg["violations"][0])

        res_invalid_dec_exp = self.handler.evaluate_compliance(
            "ACCESS_CONTROL",
            {
                "mfa_enabled": True,
                "session_timeout_minutes": "1.0e-999999999999999999999",
            },
        )
        self.assertFalse(res_invalid_dec_exp["compliant"])

        # Large integer timeout exceeding a large integer catalog max must be rejected.
        self.handler.policy_catalog["ACCESS_CONTROL"]["session_timeout_minutes"] = (
            10**20
        )
        res_big_timeout = self.handler.evaluate_compliance(
            "ACCESS_CONTROL",
            {"mfa_enabled": True, "session_timeout_minutes": 10**20 + 1},
        )
        self.assertFalse(res_big_timeout["compliant"])
        self.assertIn(str(10**20 + 1), res_big_timeout["violations"][0])

    def test_bedrock_number_coercion_preserves_precision_for_thresholds_and_scope(self):
        # Sub-ULP TLS version via Bedrock type=number must still reject.
        tls_event = {
            "actionGroup": "PolicyActions",
            "apiPath": "/evaluate",
            "httpMethod": "POST",
            "parameters": [
                {
                    "name": "policy_type",
                    "type": "string",
                    "value": "INFRASTRUCTURE_SECURITY",
                },
                {"name": "allow_public_s3", "type": "boolean", "value": "false"},
                {
                    "name": "tls_version",
                    "type": "number",
                    "value": "1.19999999999999999",
                },
                {"name": "use_vpc_endpoint", "type": "boolean", "value": "true"},
            ],
        }
        tls_body = json.loads(
            self.handler.handle_bedrock_event(tls_event)["response"]["responseBody"][
                "application/json"
            ]["body"]
        )
        self.assertFalse(tls_body["compliant"])
        self.assertIn("1.19999999999999999", tls_body["violations"][0])

        # Sub-ULP session timeout via Bedrock type=number must still reject.
        timeout_event = {
            "actionGroup": "PolicyActions",
            "apiPath": "/evaluate",
            "httpMethod": "POST",
            "parameters": [
                {"name": "policy_type", "type": "string", "value": "ACCESS_CONTROL"},
                {"name": "mfa_enabled", "type": "boolean", "value": "true"},
                {
                    "name": "session_timeout_minutes",
                    "type": "number",
                    "value": "15.0000000000000001",
                },
            ],
        }
        timeout_body = json.loads(
            self.handler.handle_bedrock_event(timeout_event)["response"][
                "responseBody"
            ]["application/json"]["body"]
        )
        self.assertFalse(timeout_body["compliant"])
        self.assertIn("15.0000000000000001", timeout_body["violations"][0])

        # Large integer scope values via Bedrock type=number must not lose precision.
        self.handler.register_exception(
            policy_type="ACCESS_CONTROL",
            exception_id="EXC-BEDROCK-BIG",
            justification="Exact account scope via Bedrock number param",
            approved_by="SecOps",
            scope={"account_id": 10**20},
        )
        for bad_acct in (str(10**20 + 1), 10**20 + 1):
            bad_event = {
                "actionGroup": "PolicyActions",
                "apiPath": "/evaluate",
                "httpMethod": "POST",
                "parameters": [
                    {"name": "policy_type", "type": "string", "value": "ACCESS_CONTROL"},
                    {"name": "mfa_enabled", "type": "boolean", "value": "false"},
                    {"name": "account_id", "type": "number", "value": bad_acct},
                    {
                        "name": "exception_id",
                        "type": "string",
                        "value": "EXC-BEDROCK-BIG",
                    },
                ],
            }
            bad_body = json.loads(
                self.handler.handle_bedrock_event(bad_event)["response"][
                    "responseBody"
                ]["application/json"]["body"]
            )
            self.assertFalse(bad_body["compliant"])
            self.assertFalse(bad_body["has_exception"])

        ok_event = {
            "actionGroup": "PolicyActions",
            "apiPath": "/evaluate",
            "httpMethod": "POST",
            "parameters": [
                {"name": "policy_type", "type": "string", "value": "ACCESS_CONTROL"},
                {"name": "mfa_enabled", "type": "boolean", "value": "false"},
                {"name": "account_id", "type": "number", "value": str(10**20)},
                {"name": "exception_id", "type": "string", "value": "EXC-BEDROCK-BIG"},
            ],
        }
        ok_body = json.loads(
            self.handler.handle_bedrock_event(ok_event)["response"]["responseBody"][
                "application/json"
            ]["body"]
        )
        self.assertTrue(ok_body["compliant"])
        self.assertTrue(ok_body["has_exception"])

    def test_explicit_none_approved_providers_frozenset_scope_and_safe_classification(
        self,
    ):
        # Explicit approved_providers=None must fail closed instead of skipping checks.
        self.handler.policy_catalog["AI_MODEL_USAGE"]["approved_providers"] = None
        res_none_prov = self.handler.evaluate_compliance(
            "AI_MODEL_USAGE",
            {
                "model_id": "anthropic.claude-3-sonnet-20240229-v1:0",
                "pii_filtering_enabled": True,
            },
        )
        self.assertFalse(res_none_prov["compliant"])
        self.assertEqual(res_none_prov["status"], "REJECTED")
        self.assertIn("provider", res_none_prov["violations"][0].lower())

        # Omitting approved_providers still skips provider filtering.
        del self.handler.policy_catalog["AI_MODEL_USAGE"]["approved_providers"]
        res_omitted_prov = self.handler.evaluate_compliance(
            "AI_MODEL_USAGE",
            {
                "model_id": "anthropic.claude-3-sonnet-20240229-v1:0",
                "pii_filtering_enabled": True,
            },
        )
        self.assertTrue(res_omitted_prov["compliant"])

        # frozenset allow-list scope matches members and rejects non-members.
        self.handler.register_exception(
            policy_type="DATA_RETENTION",
            exception_id="EXC-FROZENSET",
            justification="Immutable allow-list scope",
            approved_by="SecOps",
            scope={"environment": frozenset({"dev", "sandbox"})},
        )
        res_fs_match = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 365, "encrypted": False, "environment": "dev"},
            exception_id="EXC-FROZENSET",
        )
        self.assertTrue(res_fs_match["compliant"])
        self.assertTrue(res_fs_match["has_exception"])

        res_fs_miss = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 365, "encrypted": False, "environment": "prod"},
            exception_id="EXC-FROZENSET",
        )
        self.assertFalse(res_fs_miss["compliant"])
        self.assertFalse(res_fs_miss["has_exception"])

        # Oversized int in corrupted classification catalog list must not crash.
        self.handler.policy_catalog["DATA_RETENTION"]["classification"] = [10**5000]
        res_huge_class = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 30, "encrypted": True, "classification": "INTERNAL"},
        )
        self.assertFalse(res_huge_class["compliant"])
        self.assertEqual(len(res_huge_class["violations"]), 1)
        self.assertIn(
            "exceeding string conversion limit",
            res_huge_class["violations"][0],
        )

    def test_corrupted_exception_records_and_scopes_fail_closed(self):
        self.handler.register_exception(
            policy_type="DATA_RETENTION",
            exception_id="EXC-CORRUPT-STATE",
            justification="Integrity check",
            approved_by="SecOps",
        )

        # Truthy non-boolean active flag must not be treated as active.
        self.handler.active_exceptions["EXC-CORRUPT-STATE"]["active"] = "false"
        res_bad_active = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 365, "encrypted": False},
            exception_id="EXC-CORRUPT-STATE",
        )
        self.assertFalse(res_bad_active["compliant"])
        self.assertFalse(res_bad_active["has_exception"])
        self.assertIn("inactive", res_bad_active["exception_note"].lower())

        # Empty or non-dict corrupted scope must fail closed, not bypass checks.
        self.handler.active_exceptions["EXC-CORRUPT-STATE"]["active"] = True
        for bad_scope in ({}, "production", ["dev"]):
            self.handler.active_exceptions["EXC-CORRUPT-STATE"]["scope"] = bad_scope
            res_bad_scope = self.handler.evaluate_compliance(
                "DATA_RETENTION",
                {"retention_days": 365, "encrypted": False},
                exception_id="EXC-CORRUPT-STATE",
            )
            self.assertFalse(res_bad_scope["compliant"])
            self.assertFalse(res_bad_scope["has_exception"])
            self.assertIn("invalid scope", res_bad_scope["exception_note"].lower())

        # Valid unscoped exception (scope=None) still applies.
        self.handler.active_exceptions["EXC-CORRUPT-STATE"]["scope"] = None
        res_unscoped = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 365, "encrypted": False},
            exception_id="EXC-CORRUPT-STATE",
        )
        self.assertTrue(res_unscoped["compliant"])
        self.assertTrue(res_unscoped["has_exception"])

        # Non-dict exception record must fail closed instead of raising AttributeError.
        self.handler.active_exceptions["EXC-CORRUPT-STATE"] = None  # type: ignore[assignment]
        res_none_record = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 365, "encrypted": False},
            exception_id="EXC-CORRUPT-STATE",
        )
        self.assertFalse(res_none_record["compliant"])
        self.assertFalse(res_none_record["has_exception"])
        self.assertIn("corrupted", res_none_record["exception_note"].lower())

    def test_iso_datetime_utc_overflow_raises_value_error_and_fails_closed(self):
        for bad_expiry in (
            "0001-01-01T00:00:00+05:00",
            "9999-12-31T23:59:59-05:00",
        ):
            with self.assertRaises(ValueError):
                self.handler.register_exception(
                    policy_type="DATA_RETENTION",
                    exception_id="EXC-TZ-OVERFLOW",
                    justification="Boundary timestamp test",
                    approved_by="SecOps",
                    expires_at=bad_expiry,
                )

        self.handler.register_exception(
            policy_type="DATA_RETENTION",
            exception_id="EXC-TZ-CORRUPT",
            justification="Corrupted boundary expiry",
            approved_by="SecOps",
            expires_at="2026-12-31T00:00:00Z",
        )
        self.handler.active_exceptions["EXC-TZ-CORRUPT"]["expires_at"] = (
            "0001-01-01T00:00:00+05:00"
        )
        res_overflow_expiry = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 365, "encrypted": False},
            exception_id="EXC-TZ-CORRUPT",
        )
        self.assertFalse(res_overflow_expiry["compliant"])
        self.assertFalse(res_overflow_expiry["has_exception"])
        self.assertIn(
            "invalid expiration",
            res_overflow_expiry["exception_note"].lower(),
        )

        # Overflowing evaluation_time raises ValueError instead of OverflowError.
        self.handler.active_exceptions["EXC-TZ-CORRUPT"]["expires_at"] = (
            "2026-12-31T00:00:00Z"
        )
        with self.assertRaises(ValueError):
            self.handler.evaluate_compliance(
                "DATA_RETENTION",
                {"retention_days": 365, "encrypted": False},
                exception_id="EXC-TZ-CORRUPT",
                evaluation_time=datetime(
                    1, 1, 1, tzinfo=timezone(timedelta(hours=5))
                ),
            )

    def test_bedrock_non_string_param_type_does_not_abort_event_parsing(self):
        class _FakeType:
            def __str__(self) -> str:
                return "boolean"

        event = {
            "actionGroup": "PolicyActions",
            "apiPath": "/evaluate",
            "httpMethod": "POST",
            "parameters": [
                {"name": "policy_type", "type": "string", "value": "DATA_RETENTION"},
                {"name": "retention_days", "type": "integer", "value": "30"},
                {"name": "encrypted", "type": 10**5000, "value": "true"},
            ],
        }
        resp = self.handler.handle_bedrock_event(event)
        self.assertEqual(resp["response"]["httpStatusCode"], 200)
        body = json.loads(
            resp["response"]["responseBody"]["application/json"]["body"]
        )
        # Raw string "true" is still parsed by policy validation without crashing.
        self.assertTrue(body["compliant"])
        self.assertEqual(body["status"], "APPROVED")

        # Non-string param_type must not invoke __str__ to trigger coercion.
        self.assertEqual(
            policy_module._coerce_bedrock_value("true", _FakeType()),
            "true",
        )
        self.assertEqual(policy_module._coerce_bedrock_value("123", 123), "123")

    def test_corrupted_catalog_numeric_thresholds_fail_closed(self):
        # DATA_RETENTION max_days: invalid values and missing key fail closed.
        for bad_max in (None, float("nan"), float("inf"), True, "bad"):
            self.handler.policy_catalog["DATA_RETENTION"]["max_days"] = bad_max
            res = self.handler.evaluate_compliance(
                "DATA_RETENTION",
                {"retention_days": 30, "encrypted": True},
            )
            self.assertFalse(res["compliant"])
            self.assertEqual(res["status"], "REJECTED")
            self.assertEqual(len(res["violations"]), 1)
            self.assertIn("max_days", res["violations"][0])

        del self.handler.policy_catalog["DATA_RETENTION"]["max_days"]
        res_missing = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 30, "encrypted": True},
        )
        self.assertFalse(res_missing["compliant"])
        self.assertIn("max_days", res_missing["violations"][0])

        # ACCESS_CONTROL session_timeout_minutes: invalid values fail closed.
        for bad_timeout in (None, float("nan"), float("inf"), False, "bad"):
            self.handler.policy_catalog["ACCESS_CONTROL"][
                "session_timeout_minutes"
            ] = bad_timeout
            res = self.handler.evaluate_compliance(
                "ACCESS_CONTROL",
                {"mfa_enabled": True, "session_timeout_minutes": 10},
            )
            self.assertFalse(res["compliant"])
            self.assertEqual(res["status"], "REJECTED")
            self.assertEqual(len(res["violations"]), 1)
            self.assertIn("session_timeout_minutes", res["violations"][0])

        # INFRASTRUCTURE_SECURITY min_tls_version: invalid values fail closed.
        for bad_tls in (None, float("nan"), float("inf"), True, "bad"):
            self.handler.policy_catalog["INFRASTRUCTURE_SECURITY"][
                "min_tls_version"
            ] = bad_tls
            res = self.handler.evaluate_compliance(
                "INFRASTRUCTURE_SECURITY",
                {
                    "allow_public_s3": False,
                    "tls_version": 1.3,
                    "use_vpc_endpoint": True,
                },
            )
            self.assertFalse(res["compliant"])
            self.assertEqual(res["status"], "REJECTED")
            self.assertEqual(len(res["violations"]), 1)
            self.assertIn("min_tls_version", res["violations"][0])

        # Oversized retention_days still fails closed cleanly against a valid max_days.
        self.handler.policy_catalog["DATA_RETENTION"]["max_days"] = 90
        res_huge_days = self.handler.evaluate_compliance(
            "DATA_RETENTION",
            {"retention_days": 10**5000, "encrypted": True},
        )
        self.assertFalse(res_huge_days["compliant"])
        self.assertEqual(len(res_huge_days["violations"]), 1)
        self.assertIn(
            "exceeding string conversion limit",
            res_huge_days["violations"][0],
        )

    def test_corrupted_or_missing_catalog_boolean_flags_fail_closed(self):
        cases = [
            (
                "DATA_RETENTION",
                "encryption_required",
                {"retention_days": 30, "encrypted": True},
                False,
            ),
            (
                "ACCESS_CONTROL",
                "mfa_mandatory",
                {"mfa_enabled": True},
                False,
            ),
            (
                "ACCESS_CONTROL",
                "least_privilege_enforced",
                {"mfa_enabled": True, "least_privilege_enforced": True},
                False,
            ),
            (
                "AI_MODEL_USAGE",
                "require_pii_filtering",
                {
                    "model_id": "anthropic.claude-3-sonnet-20240229-v1:0",
                    "pii_filtering_enabled": True,
                },
                False,
            ),
            (
                "INFRASTRUCTURE_SECURITY",
                "allow_public_s3",
                {
                    "allow_public_s3": True,
                    "tls_version": 1.3,
                    "use_vpc_endpoint": True,
                },
                True,
            ),
            (
                "INFRASTRUCTURE_SECURITY",
                "require_vpc_endpoints",
                {
                    "allow_public_s3": False,
                    "tls_version": 1.3,
                    "use_vpc_endpoint": True,
                },
                False,
            ),
        ]

        for policy, flag, params, relaxing_bool in cases:
            handler = PolicyActionHandler()
            for bad_value in (None, "false", "true", 0, 1, 10**5000):
                handler.policy_catalog[policy][flag] = bad_value
                res = handler.evaluate_compliance(policy, params)
                label = policy_module._safe_repr(bad_value)
                self.assertFalse(res["compliant"], f"{policy}.{flag}={label}")
                self.assertEqual(res["status"], "REJECTED")
                self.assertTrue(
                    any(flag in v for v in res["violations"]),
                    f"Expected {flag} in {res['violations']}",
                )

            # Missing flag must fail closed cleanly (no KeyError on
            # require_vpc_endpoints and no silent bypass on other flags).
            del handler.policy_catalog[policy][flag]
            res_missing = handler.evaluate_compliance(policy, params)
            self.assertFalse(res_missing["compliant"], f"missing {policy}.{flag}")
            self.assertTrue(any(flag in v for v in res_missing["violations"]))

            # Explicit valid boolean override continues to work.
            handler.policy_catalog[policy][flag] = relaxing_bool
            relaxed_params = dict(params)
            if flag == "encryption_required":
                relaxed_params["encrypted"] = False
            elif flag == "mfa_mandatory":
                relaxed_params["mfa_enabled"] = False
            elif flag == "least_privilege_enforced":
                relaxed_params["least_privilege_enforced"] = False
            elif flag == "require_pii_filtering":
                relaxed_params["pii_filtering_enabled"] = False
            elif flag == "require_vpc_endpoints":
                relaxed_params["use_vpc_endpoint"] = False
            res_relaxed = handler.evaluate_compliance(policy, relaxed_params)
            self.assertTrue(res_relaxed["compliant"], f"relaxed {policy}.{flag}")

    def test_non_dict_catalog_entry_fails_closed(self):
        for bad_entry in (None, "invalid", ["rule"]):
            self.handler.policy_catalog["DATA_RETENTION"] = bad_entry  # type: ignore[assignment]
            res = self.handler.evaluate_compliance(
                "DATA_RETENTION",
                {"retention_days": 30, "encrypted": True},
            )
            self.assertFalse(res["compliant"])
            self.assertEqual(res["status"], "REJECTED")
            self.assertFalse(res["has_exception"])
            self.assertEqual(len(res["violations"]), 1)
            self.assertIn("dictionary", res["violations"][0].lower())

    def test_revoke_corrupted_exception_and_non_datetime_eval_time_raise_value_error(
        self,
    ):
        self.handler.register_exception(
            policy_type="DATA_RETENTION",
            exception_id="EXC-REVOKE-CORRUPT",
            justification="Integrity check",
            approved_by="SecOps",
            expires_at="2027-01-01T00:00:00Z",
        )
        for bad_eval_time in ("2026-01-01T00:00:00Z", datetime(2026, 1, 1).date(), 123):
            with self.assertRaisesRegex(ValueError, "datetime"):
                self.handler.evaluate_compliance(
                    "DATA_RETENTION",
                    {"retention_days": 180, "encrypted": False},
                    exception_id="EXC-REVOKE-CORRUPT",
                    evaluation_time=bad_eval_time,  # type: ignore[arg-type]
                )

        self.handler.active_exceptions["EXC-REVOKE-CORRUPT"] = None  # type: ignore[assignment]
        with self.assertRaisesRegex(ValueError, "corrupted"):
            self.handler.revoke_exception("EXC-REVOKE-CORRUPT")


if __name__ == "__main__":
    unittest.main()
