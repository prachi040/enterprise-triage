import inspect
import unittest
from unittest.mock import AsyncMock, patch

from playwright_linkedin_mcp_server import _answer_for, _autofill_easy_apply_step, _choose_option, prepare_linkedin_application


class LinkedInManualReviewTests(unittest.TestCase):
    def test_application_tool_does_not_expose_automatic_submission(self):
        parameters = inspect.signature(prepare_linkedin_application).parameters
        self.assertFalse(parameters["auto_submit"].default)

    def test_question_mapping_and_exact_override(self):
        answers = {"notice_period_days": "30", "expected_salary": "25000", "willing_to_relocate": "Yes",
                   "ai_ml_years": 4, "questions": {"What is your notice period?": "60"}}
        self.assertEqual(_answer_for("What is your notice period?*", answers), "60")
        self.assertEqual(_answer_for("What is your expected salary package (in AED)?", answers), "25000")
        self.assertEqual(_answer_for("Are you willing to relocate?", answers), "Yes")
        self.assertEqual(_answer_for("How many years of hands-on experience do you have in AI/ML engineering within critical facilities environments, such as data centers?", answers), 4)
        self.assertIsNone(_answer_for("Unknown question", answers))


class LinkedInFormTests(unittest.IsolatedAsyncioTestCase):
    async def test_fills_textarea_and_radio_and_reports_unknown_required(self):
        field = AsyncMock()
        field.is_visible.return_value = field.is_enabled.return_value = True
        field.input_value.return_value = ""
        field.evaluate.return_value = {"label": "What is your notice period?*", "type": "textarea",
                                      "required": True, "value": "", "checked": False}
        radio = AsyncMock()
        radio.is_visible.return_value = radio.is_enabled.return_value = True
        radio.evaluate.return_value = {"label": "Are you flexible to relocate?*", "type": "radio",
                                       "required": True, "value": "", "checked": False, "option": "Yes"}
        unknown = AsyncMock()
        unknown.is_visible.return_value = unknown.is_enabled.return_value = True
        unknown.input_value.return_value = ""
        unknown.evaluate.return_value = {"label": "Unknown question*", "type": "text",
                                         "required": True, "value": "", "checked": False}
        page = AsyncMock()
        page.query_selector_all.side_effect = lambda selector: [field, radio, unknown] if "textarea" in selector else [radio]
        with patch("playwright_linkedin_mcp_server._field_details", side_effect=lambda element: element.evaluate.return_value):
            filled, missing = await _autofill_easy_apply_step(page, {"notice_period_days": "30", "willing_to_relocate": "Yes"})
        self.assertEqual(filled, ["What is your notice period?*", "Are you flexible to relocate?*"])
        self.assertEqual(missing, ["Unknown question*"])
        field.fill.assert_awaited_once_with("30")
        radio.check.assert_awaited_once()

    async def test_selects_matching_option(self):
        field = AsyncMock()
        self.assertTrue(await _choose_option(field, {"type": "select", "options": [{"label": "Yes", "value": "1"}]}, True))
        field.select_option.assert_awaited_once_with("1")


if __name__ == "__main__":
    unittest.main()
