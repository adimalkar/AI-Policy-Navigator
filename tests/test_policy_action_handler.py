from datetime import datetime, timezone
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


if __name__ == "__main__":
    unittest.main()
