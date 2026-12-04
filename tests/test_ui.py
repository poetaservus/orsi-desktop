from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtCore import QEvent, QPoint, Qt
    from PySide6.QtGui import QFont, QPalette
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QLabel, QWidget
    from tests.test_attachment_composer import wait_for

    from app.conversation.context import ContextBudget
    from app.ui.chat import ChatView
    from app.ui.main_window import MainWindow
    from app.state.storage import JsonStore
except ImportError:
    QApplication = None


@unittest.skipIf(QApplication is None, "PySide6 is not installed")
class UiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_window_is_explicitly_chat_only_and_has_no_action_controls(self):
        window = MainWindow(None, "HOSTNAME-SHOULD-NOT-APPEAR")
        self.assertEqual(window.windowTitle(), "O.R.S.I")
        self.assertEqual(window.input.placeholderText(), "Ask O.R.S.I.")
        self.assertEqual(window.activity.text(), "Ready · Chat only")
        self.assertFalse(hasattr(window, "undo"))
        visible_text = [label.text() for label in window.findChildren(QLabel)]
        self.assertNotIn("HOSTNAME-SHOULD-NOT-APPEAR", visible_text)
        window.close()

    def test_context_gauge_is_visible_in_composer_and_shows_capacity_on_hover(self):
        class FakeInference:
            available_modes = ("local",)
            mode = "local"
            context_length = 32768

            @staticmethod
            def consume_notice():
                return None

        window = MainWindow(None, "TEST-HOST", inference=FakeInference())

        self.assertEqual(window.context_window.accessibleName(), "Context Window")
        self.assertEqual(window.context_window.context_limit, 32768)
        self.assertIn("0% (0 of 32,768 tokens)", window.context_window.toolTip())
        self.assertFalse(window.context_window.findChildren(QLabel))
        self.assertIs(window.context_window.parentWidget(), window._composer_row)
        self.assertFalse(window.context_window.isHidden())
        window.settings_button.click()
        self.assertFalse(window.settings_panel.isHidden())
        self.assertIs(window.context_window.parentWidget(), window._composer_row)
        window.close()

    def test_corner_controls_remain_visible_without_a_retracting_header(self):
        window = MainWindow(None, "TEST-HOST")
        try:
            window.resize(1280, 800)
            window.show()
            QApplication.processEvents()

            self.assertTrue(window.history_button.isVisible())
            self.assertEqual(window.history_button.accessibleName(), "Conversation history")

            self.assertFalse(hasattr(window, "topbar"))
            self.assertFalse(hasattr(window, "_topbar_hide_timer"))
            self.assertTrue(window.new_session_button.isVisible())
            self.assertTrue(window.settings_button.isVisible())
            QApplication.sendEvent(window.app_controls, QEvent(QEvent.Type.Leave))
            QApplication.processEvents()
            self.assertEqual(window.app_controls.pos(), QPoint(8, 8))
            window.settings_button.click()
            self.assertTrue(window.settings_panel.isVisible())
            self.assertFalse(window.settings_button.isEnabled())
            window.settings_panel.close_button.click()
            animation = window.settings_panel.close_button.animation
            self.assertEqual(animation.state(), animation.State.Running)
            animation.setCurrentTime(animation.duration())
            self.assertFalse(window.settings_panel.isVisible())
            self.assertTrue(window.settings_button.isEnabled())
        finally:
            window.close()

    def test_context_gauge_uses_conversation_estimate(self):
        class FakeService:
            @staticmethod
            def estimated_context_tokens():
                return 1200

        class FakeInference:
            available_modes = ("local",)
            mode = "local"
            context_length = 8192

            @staticmethod
            def consume_notice():
                return None

        window = MainWindow(FakeService(), "TEST-HOST", inference=FakeInference())
        self.assertEqual(window.context_window.used_tokens, 1200)
        self.assertIn("1,200 of 8,192 tokens", window.context_window.toolTip())
        self.assertIn("Estimated next request: 15%", window.context_window.toolTip())
        window.close()

    def test_context_gauge_uses_shared_budget_and_includes_draft(self):
        budget = ContextBudget(
            model_context_limit=8_192,
            system_message_tokens=100,
            conversation_tokens=300,
            structured_tool_history_tokens=400,
            capability_schema_reserve=200,
            requested_output_reserve=512,
            safety_buffer=256,
            total_estimated_request_tokens=1_768,
            remaining_tokens=6_424,
        )

        class FakeService:
            @staticmethod
            def context_budget():
                return budget

            @staticmethod
            def estimated_context_tokens():
                raise AssertionError("The legacy estimate must not be used when a budget exists.")

            @staticmethod
            def reported_context_tokens():
                raise AssertionError("Past provider usage must never drive the gauge.")

        class FakeInference:
            available_modes = ("local",)
            mode = "local"
            context_length = 4_096

            @staticmethod
            def consume_notice():
                return None

        window = MainWindow(FakeService(), "TEST-HOST", inference=FakeInference())

        self.assertEqual(window.context_window.context_limit, 8_192)
        self.assertEqual(window.context_window.used_tokens, 1_768)
        tooltip = window.context_window.toolTip()
        self.assertIn("22% (1,768 of 8,192 tokens)", tooltip)
        self.assertIn("Reply and safety reserves: 768", tooltip)
        self.assertIn("Remaining: 6,424 tokens", tooltip)
        with patch.object(window.service, "context_budget", side_effect=AssertionError("recounted history")):
            window.input.setPlainText("a" * 4_000)
            QTest.qWait(200)
            self.assertEqual(window.context_window.used_tokens, 2_784)
            self.assertIn("Draft: 1,016", window.context_window.toolTip())
            window.input.clear()
            QTest.qWait(200)
            self.assertEqual(window.context_window.used_tokens, 1_768)
        window.close()

    def test_archived_startup_session_shows_empty_chat_and_intro(self):
        from app.conversation.orchestrator import ConversationService
        from app.conversation.store import ConversationStore
        from tests.test_conversation import RecordingInference

        class UiInference(RecordingInference):
            available_modes = ("local",)
            mode = "local"
            context_length = 8192

            @staticmethod
            def consume_notice():
                return None

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "conversation.json"
            previous = ConversationStore(path)
            previous.append("user", "Old chat")
            service = ConversationService(UiInference(), ConversationStore(path))
            service.new_session(preserve_history=True)
            window = MainWindow(service, "TEST-HOST", inference=service.inference)
            try:
                window.show()
                QApplication.processEvents()
                self.assertEqual(window.chat._messages, [])
                self.assertEqual(window.context_window.used_tokens, 0)
                self.assertTrue(window._intro_active)
                self.assertFalse(window.startup_greeting.isHidden())
                self.assertEqual(len(list((path.parent / "archives").glob("*.json"))), 1)
            finally:
                window.close()

    def test_new_session_button_clears_view_without_resetting_persisted_session(self):
        class FakeService:
            used = 1200
            reset_count = 0

            def estimated_context_tokens(self):
                return self.used

            def new_session(self):
                self.reset_count += 1
                self.used = 0

        class FakeInference:
            available_modes = ("local",)
            mode = "local"
            context_length = 8192

            @staticmethod
            def consume_notice():
                return None

        service = FakeService()
        window = MainWindow(service, "TEST-HOST", inference=FakeInference())
        window.chat.add_message("User", "Old conversation")

        window.new_session_button.click()
        wait_for(lambda: window.thread is None)

        self.assertEqual(service.reset_count, 0)
        self.assertEqual(window.chat._messages, [])
        self.assertEqual(window.context_window.used_tokens, 0)
        self.assertFalse(window.startup_greeting.isHidden())
        self.assertEqual(window.composer.y(), (window._content.height() - 110) // 2)
        self.assertEqual(window.new_session_button.accessibleName(), "New session")
        self.assertEqual(window.settings_button.accessibleName(), "Settings")
        self.assertTrue(window.settings_button.isEnabled())
        window.close()

    def test_composer_preserves_large_multiline_pastes_and_shift_enter(self):
        self.app.setFont(QFont("Arial", 10))
        window = MainWindow(None, "TEST-HOST")
        self.assertEqual(window.composer.height(), 110)
        self.assertEqual(window.input.height(), 41)
        self.assertEqual(window.send.size().width(), 34)
        # The integrated composer alignment uses the full 34-pixel control row.
        self.assertEqual(window.send.pos().y(), 0)
        self.assertEqual(window.input.font().family(), "Saira")
        self.assertEqual(window.input.font().weight(), 400)
        self.assertEqual(
            window.input.palette().color(QPalette.ColorRole.PlaceholderText).name(),
            "#a2a8ba",
        )
        self.assertEqual(
            window.input.verticalScrollBarPolicy(),
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff,
        )
        self.assertEqual(
            window.input.horizontalScrollBarPolicy(),
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff,
        )
        surface, chat = window.bottom_glass.backdrop_widgets()
        self.assertIs(surface, window._content)
        self.assertIs(chat, window.chat)
        self.assertTrue(window.settings_panel.isAncestorOf(window.model_selector))
        pasted = ("A full paragraph.\n\n" * 3000).rstrip()
        window.input.setPlainText(pasted)

        self.assertEqual(window.input.toPlainText(), pasted)
        self.assertGreater(len(window.input.toPlainText()), 32767)

        window.input.clear()
        QTest.keyClick(
            window.input,
            Qt.Key.Key_Return,
            Qt.KeyboardModifier.ShiftModifier,
        )
        self.assertEqual(window.input.toPlainText(), "\n")
        window.close()

    def test_reference_layout_matches_mockup_geometry(self):
        window = MainWindow(None, "TEST-HOST")
        window.resize(1920, 1080)
        window.show()
        QApplication.processEvents()

        self.assertEqual(window.app_controls.height(), 28)
        self.assertEqual(window.composer.width(), 799)
        self.assertEqual(window.composer.height(), 110)
        self.assertEqual(window.composer.y(), (window._content.height() - 110) // 2)
        self.assertLessEqual(abs(window.composer.x() - 560), 1)
        self.assertLessEqual(
            abs(window._content.width() - window.composer.geometry().right() - 1 - 561),
            1,
        )
        self.assertEqual(window.startup_greeting.text(), "Lets Roll.")
        self.assertEqual(window.startup_greeting.font().weight(), QFont.Weight.Light)
        self.assertTrue(window.startup_greeting.isVisible())
        self.assertLess(window.startup_greeting.geometry().bottom(), window.composer.y())
        self.assertEqual(window.bottom_glass.x(), 0)
        self.assertEqual(window.bottom_glass.width(), window._content.width())
        self.assertEqual(window.bottom_glass.y(), window.composer.y())
        self.assertEqual(
            window.bottom_glass.height(),
            window._content.height() - window.bottom_glass.y(),
        )
        middle_panel = window._content.middle_panel_rect()
        self.assertFalse(window._content._background.isNull())
        self.assertEqual(middle_panel.width(), 1120)
        self.assertEqual(middle_panel.x(), 400)
        self.assertTrue(window.composer.isAncestorOf(window.context_window))
        self.assertTrue(window.settings_panel.isHidden())
        window.close()

    def test_greeting_setting_updates_and_persists_intro_message(self):
        with tempfile.TemporaryDirectory() as directory:
            store = JsonStore(Path(directory) / "ui_preferences_v1.json")
            window = MainWindow(None, "TEST-HOST", preferences_store=store)
            window.show()
            QApplication.processEvents()

            self.assertEqual(window.startup_greeting.text(), "Lets Roll.")
            self.assertEqual(window.greeting_input.text(), "Lets Roll.")

            window.settings_button.click()
            window.greeting_input.setText("Ready?")
            QApplication.processEvents()

            self.assertEqual(window.startup_greeting.text(), "Ready?")
            window.greeting_input.editingFinished.emit()
            window.close()

            restored = MainWindow(None, "TEST-HOST", preferences_store=store)
            restored.show()
            QApplication.processEvents()

            self.assertEqual(restored.startup_greeting.text(), "Ready?")
            self.assertEqual(restored.greeting_input.text(), "Ready?")
            restored.close()

    def test_first_message_transitions_composer_to_chat_layout(self):
        class FakeService:
            reset_count = 0

            @staticmethod
            def run(message, activity):
                del activity
                return f"Reply to {message}"

            def new_session(self):
                self.reset_count += 1

        window = MainWindow(FakeService(), "TEST-HOST")
        window.resize(1280, 800)
        window.show()
        QApplication.processEvents()

        intro_y = (window._content.height() - 110) // 2
        normal_y = window._content.height() - 152
        self.assertEqual(window.composer.y(), intro_y)
        self.assertTrue(window.startup_greeting.isVisible())

        window.input.setText("hello")
        window.submit()
        QApplication.processEvents()

        self.assertEqual(window.chat._messages[0].label.text(), "hello")
        self.assertFalse(window._intro_active)
        self.assertIsNotNone(window._intro_transition)
        self.assertTrue(window.startup_greeting.isVisible())

        QTest.qWait(120)
        QApplication.processEvents()
        self.assertGreater(window.startup_greeting_opacity.opacity(), 0.0)
        self.assertLess(window.startup_greeting_opacity.opacity(), 1.0)

        for _ in range(100):
            QApplication.processEvents()
            if window.thread is None:
                break
            QTest.qWait(10)
        QTest.qWait(380)
        QApplication.processEvents()

        self.assertEqual(window.composer.y(), normal_y)
        self.assertFalse(window.startup_greeting.isVisible())
        self.assertEqual(window.chat._messages[1].label.text(), "Reply to hello")

        window.new_session_button.click()
        wait_for(lambda: window.thread is None)
        self.assertTrue(window._intro_active)
        self.assertIsNotNone(window._intro_transition)
        self.assertTrue(window.startup_greeting.isVisible())
        self.assertEqual(window.chat._messages, [])
        self.assertLess(window.startup_greeting_opacity.opacity(), 1.0)

        QTest.qWait(380)
        QApplication.processEvents()
        self.assertEqual(window.composer.y(), intro_y)
        self.assertTrue(window.startup_greeting.isVisible())
        self.assertAlmostEqual(window.startup_greeting_opacity.opacity(), 1.0)
        window.close()

    def test_compact_window_keeps_the_gauge_next_to_send(self):
        window = MainWindow(None, "TEST-HOST")
        window.resize(1280, 700)
        window.show()
        QApplication.processEvents()

        self.assertEqual(window._content_layout.contentsMargins().top(), 44)
        for width in (760, 1280, 1920):
            window.resize(width, 700)
            QApplication.processEvents()
            gauge = window.context_window.geometry()
            self.assertLess(window.microphone_placeholder.geometry().right(), gauge.left())
            self.assertLess(gauge.right(), window.action_slot.geometry().left())
            self.assertEqual(gauge.width(), gauge.height())
            self.assertTrue(window._composer_row.rect().contains(gauge))
        window.resize(1280, 700)
        QApplication.processEvents()
        middle_panel = window._content.middle_panel_rect()
        panel_right_space = window._content.width() - middle_panel.right() - 1
        self.assertLessEqual(abs(middle_panel.x() - panel_right_space), 1)
        composer_right_space = window._content.width() - window.composer.geometry().right() - 1
        self.assertLessEqual(abs(window.composer.x() - composer_right_space), 1)
        window.chat.add_message("Agent", "A compact response")
        QApplication.processEvents()
        response_left = window.chat._messages[0].mapTo(window._content, QPoint(0, 0)).x()
        self.assertGreaterEqual(response_left, middle_panel.x())
        window.close()

    def test_cloud_selector_asks_only_for_missing_key_and_keeps_it_in_memory(self):
        class FakeInference:
            available_modes = ("local", "cloud")
            mode = "local"
            cloud_has_api_key = False
            cloud_provider_name = "Test Cloud"

            def set_mode(self, mode):
                self.mode = mode

            def set_cloud_api_key(self, key):
                self.cloud_has_api_key = bool(key)
                self.received_key = key

            @staticmethod
            def consume_notice():
                return None

        inference = FakeInference()
        window = MainWindow(None, "TEST-HOST", inference=inference)
        cloud_index = window.model_selector.findData("cloud")
        self.assertEqual(window.model_selector.itemText(cloud_index), "Cloud · Test Cloud")

        with patch(
            "PySide6.QtWidgets.QMessageBox.question",
            side_effect=AssertionError("Cloud mode must not show a warning"),
        ), patch(
            "app.ui.main_window.QInputDialog.getText",
            return_value=("session-only-key", True),
        ):
            window.model_selector.setCurrentIndex(cloud_index)

        self.assertEqual(inference.mode, "cloud")
        self.assertEqual(inference.received_key, "session-only-key")
        self.assertEqual(window.activity.text(), "Ready · Cloud · Chat only")
        window.close()

    def test_metadata_status_and_cloud_readiness_without_a_warning(self):
        class FakeService:
            agent_enabled = True
            agent_error = None
            shutdown_called = False

            @staticmethod
            def estimated_context_tokens():
                return 0

            def shutdown(self):
                self.shutdown_called = True

        class FakeInference:
            available_modes = ("local", "cloud")
            mode = "cloud"
            context_length = 8192
            cloud_has_api_key = True
            cloud_provider_name = "Test Cloud"

            @staticmethod
            def consume_notice():
                return None

        service = FakeService()
        window = MainWindow(service, "TEST-HOST", inference=FakeInference())

        self.assertEqual(
            window.activity.text(),
            "Ready · Cloud · Agent · Portable-root read · Metadata only",
        )
        with patch("PySide6.QtWidgets.QMessageBox.question") as question:
            self.assertTrue(window._ensure_cloud_ready())
            question.assert_not_called()

        window.close()
        self.assertTrue(service.shutdown_called)

    def test_full_local_status_and_cloud_readiness_without_a_warning(self):
        class FakeService:
            agent_enabled = True
            agent_error = None
            host_read_scope = "full_local"

            @staticmethod
            def estimated_context_tokens():
                return 0

        class FakeInference:
            available_modes = ("local", "cloud")
            mode = "local"
            context_length = 8192
            cloud_has_api_key = True
            cloud_provider_name = "Test Cloud"

            @staticmethod
            def consume_notice():
                return None

        window = MainWindow(FakeService(), "TEST-HOST", inference=FakeInference())

        self.assertEqual(
            window.activity.text(),
            "Ready · Local · Agent · Full local read · Metadata only",
        )
        with patch("PySide6.QtWidgets.QMessageBox.question") as question:
            self.assertTrue(window._ensure_cloud_ready())
            question.assert_not_called()
        window.close()

    def test_listing_status_and_cloud_readiness_without_a_warning_for_directory_data(self):
        class FakeService:
            agent_enabled = True
            agent_error = None
            host_read_scope = "full_local"
            agent_capabilities = ("filesystem.list", "filesystem.stat")

            @staticmethod
            def estimated_context_tokens():
                return 0

        class FakeInference:
            available_modes = ("local", "cloud")
            mode = "local"
            context_length = 8192
            cloud_has_api_key = True
            cloud_provider_name = "Test Cloud"

            @staticmethod
            def consume_notice():
                return None

        window = MainWindow(FakeService(), "TEST-HOST", inference=FakeInference())
        self.assertEqual(
            window.activity.text(),
            "Ready · Local · Agent · Full local read · Metadata + listing",
        )
        with patch("PySide6.QtWidgets.QMessageBox.question") as question:
            self.assertTrue(window._ensure_cloud_ready())
            question.assert_not_called()
        window.close()

    def test_find_status_and_cloud_readiness_without_a_warning(self):
        class FakeService:
            agent_enabled = True
            agent_error = None
            host_read_scope = "full_local"
            agent_capabilities = ("filesystem.find", "filesystem.stat")

            @staticmethod
            def estimated_context_tokens():
                return 0

        class FakeInference:
            available_modes = ("local", "cloud")
            mode = "local"
            context_length = 8192
            cloud_has_api_key = True
            cloud_provider_name = "Test Cloud"

            @staticmethod
            def consume_notice():
                return None

        window = MainWindow(FakeService(), "TEST-HOST", inference=FakeInference())
        self.assertEqual(
            window.activity.text(),
            "Ready · Local · Agent · Full local read · Metadata + find",
        )
        with patch("PySide6.QtWidgets.QMessageBox.question") as question:
            self.assertTrue(window._ensure_cloud_ready())
            question.assert_not_called()
        window.close()

    def test_text_read_status_and_cloud_readiness_without_a_warning_for_file_content(self):
        class FakeService:
            agent_enabled = True
            agent_error = None
            host_read_scope = "full_local"
            agent_capabilities = (
                "filesystem.list",
                "filesystem.read_text",
                "filesystem.stat",
            )

            @staticmethod
            def estimated_context_tokens():
                return 0

        class FakeInference:
            available_modes = ("local", "cloud")
            mode = "local"
            context_length = 8192
            cloud_has_api_key = True
            cloud_provider_name = "Test Cloud"

            @staticmethod
            def consume_notice():
                return None

        window = MainWindow(FakeService(), "TEST-HOST", inference=FakeInference())
        self.assertEqual(
            window.activity.text(),
            "Ready · Local · Agent · Full local read · Metadata + listing + text",
        )
        with patch("PySide6.QtWidgets.QMessageBox.question") as question:
            self.assertTrue(window._ensure_cloud_ready())
            question.assert_not_called()
        window.close()

    def test_search_status_and_cloud_readiness_without_a_warning_for_matching_snippets(self):
        class FakeService:
            agent_enabled = True
            agent_error = None
            host_read_scope = "full_local"
            agent_capabilities = (
                "filesystem.list",
                "filesystem.read_text",
                "filesystem.search",
                "filesystem.stat",
            )

            @staticmethod
            def estimated_context_tokens():
                return 0

        class FakeInference:
            available_modes = ("local", "cloud")
            mode = "local"
            context_length = 8192
            cloud_has_api_key = True
            cloud_provider_name = "Test Cloud"

            @staticmethod
            def consume_notice():
                return None

        window = MainWindow(FakeService(), "TEST-HOST", inference=FakeInference())
        self.assertEqual(
            window.activity.text(),
            "Ready · Local · Agent · Full local read · Metadata + listing + text + search",
        )
        with patch("PySide6.QtWidgets.QMessageBox.question") as question:
            self.assertTrue(window._ensure_cloud_ready())
            question.assert_not_called()
        window.close()

    def test_agent_start_failure_falls_back_visibly_to_chat_only(self):
        class FakeService:
            agent_enabled = False
            agent_error = "Agent mode could not start safely. Chat-only mode remains available."

            @staticmethod
            def estimated_context_tokens():
                return 0

        class FakeInference:
            available_modes = ("local",)
            mode = "local"
            context_length = 8192

            @staticmethod
            def consume_notice():
                return None

        window = MainWindow(FakeService(), "TEST-HOST", inference=FakeInference())

        self.assertEqual(window.activity.text(), "Agent unavailable · Chat only")
        self.assertEqual(
            window.chat._messages[0].label.text(),
            "Agent mode could not start safely. Chat-only mode remains available.",
        )
        window.close()

    def test_messages_have_no_name_tags_and_use_requested_sides(self):
        chat = ChatView()
        chat.add_message("User", "A user message")
        chat.add_message("Agent", "An O.R.S.I reply")

        self.assertEqual(chat._messages[0].objectName(), "userMessage")
        self.assertEqual(chat._messages[1].objectName(), "orsiMessage")
        self.assertEqual(chat._messages[0].label.text(), "A user message")
        self.assertEqual(chat._messages[1].label.text(), "An O.R.S.I reply")
        margins = chat._messages[0].layout().contentsMargins()
        self.assertEqual((margins.left(), margins.top(), margins.right(), margins.bottom()), (16, 10, 16, 10))
        chat.close()

    def test_message_copy_actions_are_hover_only_and_copy_both_sides(self):
        chat = ChatView()
        chat.resize(1000, 600)
        chat.show()
        chat.add_message("User", "Copy the user message")
        chat.add_message("Agent", "Copy the O.R.S.I response", duration_seconds=1.2)
        QApplication.processEvents()

        for band, expected in zip(
            chat._message_bands,
            ("Copy the user message", "Copy the O.R.S.I response"),
            strict=True,
        ):
            self.assertTrue(band.copy_button.isHidden())
            QApplication.sendEvent(band, QEvent(QEvent.Type.Enter))
            self.assertFalse(band.copy_button.isHidden())
            self.assertFalse(band.copy_button.icon().isNull())
            copy_icon = band.copy_button.icon().cacheKey()
            band.copy_button.click()
            self.assertEqual(QApplication.clipboard().text(), expected)
            self.assertEqual(band.copy_button.text(), "")
            self.assertEqual(band.copy_button.accessibleName(), "Copied")
            self.assertNotEqual(band.copy_button.icon().cacheKey(), copy_icon)

        QTest.qWait(1500)
        for band in chat._message_bands:
            self.assertFalse(band.copy_button.copy_succeeded)
            self.assertEqual(band.copy_button.accessibleName(), "Copy message")

        user_band, assistant_band = chat._message_bands
        user_copy_y = user_band.copy_button.mapTo(user_band, QPoint()).y()
        user_message_y = user_band.message.mapTo(user_band, QPoint()).y()
        self.assertLess(user_copy_y, user_message_y)
        assistant_copy_y = assistant_band.copy_button.mapTo(
            assistant_band,
            QPoint(),
        ).y()
        assistant_message_bottom = (
            assistant_band.message.mapTo(assistant_band, QPoint()).y()
            + assistant_band.message.height()
        )
        self.assertGreater(assistant_copy_y, assistant_message_bottom)

        chat.close()

    def test_response_counter_changes_from_working_to_worked(self):
        chat = ChatView()
        chat.show()

        self.assertIsNone(chat.set_thinking(True))
        QTest.qWait(140)
        QApplication.processEvents()
        self.assertTrue(chat.working_label.text().startswith("Working for "))
        working_bottom = (
            chat.working_label.mapTo(chat._thinking_row, QPoint()).y()
            + chat.working_label.height()
        )
        dots_y = chat.thinking_dots.mapTo(chat._thinking_row, QPoint()).y()
        self.assertGreaterEqual(dots_y, working_bottom)

        duration = chat.set_thinking(False)
        self.assertIsNotNone(duration)
        self.assertGreaterEqual(duration, 0.1)
        chat.add_message("Agent", "Finished", duration_seconds=duration)
        self.assertTrue(
            chat._message_bands[-1].timing_label.text().startswith("Worked for ")
        )
        self.assertTrue(chat._thinking_row.isHidden())
        chat.close()

    def test_wrapped_assistant_response_reserves_every_rendered_line(self):
        window = MainWindow(None, "TEST-HOST")
        window.resize(1229, 543)
        window.show()
        content = (
            "The concept of redemption can vary widely depending on cultural, religious, "
            "or personal beliefs. Generally, it involves the act of making amends for past "
            "wrongs, turning away from harmful behaviors, and striving to become a better "
            "person. However, the true measure of redemption is subjective and can be "
            "deeply personal. What aspect of redemption are you considering?"
        )
        window.chat.add_message("Agent", content, duration_seconds=0.7)
        QApplication.processEvents()

        label = window.chat._messages[-1].label
        bounds = label.fontMetrics().boundingRect(
            label.rect().adjusted(0, 0, 0, 100_000),
            int(Qt.TextFlag.TextWordWrap | Qt.TextFlag.TextExpandTabs),
            label.text(),
        )
        self.assertGreaterEqual(
            label.height(),
            bounds.height() + max(2, label.fontMetrics().descent()),
        )
        self.assertGreater(window.chat._message_bands[-1].height(), label.height())
        window.close()

    def test_assistant_code_uses_readonly_box_and_working_copy_button(self):
        chat = ChatView()
        chat.add_message(
            "Agent",
            "Use this:\n\n```python\nprint('hello')\n```\n\nThen run it.",
        )
        message = chat._messages[0]

        self.assertEqual(len(message._code_blocks), 1)
        block = message._code_blocks[0]
        self.assertEqual(block.language.text(), "python")
        self.assertEqual(block.editor.toPlainText(), "print('hello')")
        self.assertTrue(block.editor.isReadOnly())

        copy_icon = block.copy_button.icon().cacheKey()
        block.copy_button.click()

        self.assertEqual(QApplication.clipboard().text(), "print('hello')")
        self.assertEqual(block.copy_button.text(), "")
        self.assertEqual(block.copy_button.accessibleName(), "Copied")
        self.assertNotEqual(block.copy_button.icon().cacheKey(), copy_icon)
        QTest.qWait(1500)
        self.assertEqual(block.copy_button.icon().cacheKey(), copy_icon)
        self.assertEqual(block.copy_button.accessibleName(), "Copy code")
        with patch("app.ui.copy_button.QApplication.clipboard") as clipboard:
            clipboard.return_value.text.return_value = "clipboard busy"
            block.copy_button.click()
        self.assertFalse(block.copy_button.copy_succeeded)
        self.assertEqual(block.copy_button.icon().cacheKey(), copy_icon)
        self.assertEqual(
            [label.text() for label in message._text_labels],
            ["Use this:", "Then run it."],
        )
        chat.close()

    def test_formatted_reply_renders_prose_and_copies_original_code_and_markdown(self):
        content = (
            "### Controls\n\nUse **arrow keys** to move and `Space` to restart.\n\n"
            "- Stay inside the window.\n- Keep the ball above the paddle.\n\n"
            "```python\nprint('**literal code**')\n```"
        )
        window = MainWindow(None, "TEST-HOST")
        window.resize(760, 600)
        window.show()
        window.chat.add_message("Agent", content)
        QApplication.processEvents()
        message = window.chat._messages[-1]
        label = message.label
        label.setSelection(0, len(label.plain_text()))
        selected = label.selectedText()
        self.assertIn("Controls", selected)
        self.assertIn("arrow keys", selected)
        self.assertNotIn("###", selected)
        self.assertNotIn("**", selected)
        self.assertNotIn("`Space`", selected)
        self.assertEqual(message._code_blocks[0].editor.toPlainText(), "print('**literal code**')")
        for width in (760, 1280):
            window.resize(width, 700)
            QApplication.processEvents()
            self.assertGreaterEqual(label.height(), label.heightForWidth(label.width()))
        window.chat._message_bands[-1].copy_button.click()
        self.assertEqual(QApplication.clipboard().text(), content)
        window.close()

    def test_markdown_response_does_not_embed_images_or_raw_html(self):
        from app.ui.markdown import MarkdownLabel
        content = "**Answer**\n\n![image](file:///private.png)\n\n<img src='file:///private.png'>"
        label = MarkdownLabel(content)
        self.assertIn("Answer", label.plain_text())
        self.assertIn("[Image]", label.plain_text())
        self.assertNotIn("<img", label.document.toHtml())
        self.assertEqual(label.text(), content)
        label.close()

    def test_inline_references_wrap_and_copy_as_text_after_image_removal(self):
        from app.ui.markdown import MarkdownLabel
        source = "![image](file:///private.png)\n\n😀 Use `main`, `.png`, and `a long image filename with spaces.png`."
        label = MarkdownLabel(source)
        label.setFont(QFont("Arial", 14))
        label.refresh_formatting()
        label.resize(190, label.heightForWidth(190) + 8)
        label.show()
        QApplication.processEvents()
        self.assertTrue(label.isReadOnly())
        self.assertEqual(len(label._inline_spans), 3)
        selected_codes = []
        from PySide6.QtGui import QTextCursor
        for position, length in label._inline_spans:
            cursor = QTextCursor(label.document)
            cursor.setPosition(position)
            cursor.setPosition(position + length, QTextCursor.MoveMode.KeepAnchor)
            selected_codes.append(cursor.selectedText())
            self.assertEqual(cursor.charFormat().fontFamilies(), label.font().families())
        self.assertEqual(selected_codes, ["main", ".png", "a long image filename with spaces.png"])
        self.assertGreater(len(label._inline_backgrounds()), 3)  # Long reference spans multiple lines.
        label.selectAll()
        label.copy()
        self.assertEqual(QApplication.clipboard().text(), label.plain_text())
        self.assertIn("😀 Use main", label.selectedText())
        self.assertEqual(label.text(), source)
        label.close()

    def test_user_fenced_text_remains_a_plain_message(self):
        chat = ChatView()
        content = "```python\nprint('not generated')\n```"
        chat.add_message("User", content)

        self.assertEqual(chat._messages[0]._code_blocks, [])
        self.assertEqual(chat._messages[0].label.text(), content)
        chat.close()

    def test_bullets_stay_small_and_aligned_with_wrapped_nested_items(self):
        from PySide6.QtGui import QFontMetricsF, QTextCursor, QTextListFormat
        from app.ui.markdown import MarkdownLabel
        source = (
            "- **First:** a long sentence that wraps over several lines at a narrow width.\n"
            "    - Nested `report.json`\n\n"
            "1. Numbered item\n2. Another numbered item\n\n"
            "- [x] Finished task\n- [ ] Pending task"
        )
        label = MarkdownLabel(source)
        try:
            for pixels in (18, 24):
                font = QFont("Saira")
                font.setPixelSize(pixels)
                label.setFont(font)
                label.refresh_formatting()
                for width in (220, 520):
                    label.resize(width, label.heightForWidth(width) + 8)
                    label.show()
                    QApplication.processEvents()
                    markers = label._bullet_markers()
                    self.assertEqual(len(markers), 2)  # Numbered and task markers remain native.
                    self.assertGreater(markers[1][0].left(), markers[0][0].left())
                    block = label.document.begin()
                    cursor = QTextCursor(block)
                    origin = label.cursorRect(cursor)
                    metrics = QFontMetricsF(cursor.charFormat().font().resolve(label.document.defaultFont()))
                    rectangle = markers[0][0]
                    self.assertLess(rectangle.width(), metrics.capHeight() / 2)
                    self.assertGreaterEqual(origin.left() - rectangle.right(), 7)
                    self.assertAlmostEqual(rectangle.center().y(),
                        origin.top() + block.layout().lineAt(0).ascent() - metrics.capHeight() / 2)
                    self.assertEqual(block.textList().format().style(), QTextListFormat.Style.ListDisc)
                    if width == 220:
                        self.assertGreater(block.layout().lineCount(), 1)
                    label.selectAll()
                    label.copy()
                    self.assertEqual(QApplication.clipboard().text(), label.plain_text())
                    self.assertEqual(label.text(), source)
                    self.assertIn("report.json", label.selectedText())
                    self.assertEqual(label._bullet_markers(), markers)
        finally:
            label.close()

    def test_user_bubbles_fit_wrapped_lines_without_extra_right_space(self):
        window = MainWindow(None, "PREVIEW")
        window.resize(1280, 900)
        window.show()
        samples = (
            "can you modify this code so i can control the ball? instead of bouncing "
            "i want to control where it goes with WASD",
            "One more detail:\nKeep the existing spacing and rounded corners.\nOnly change the background.",
            "i",
        )
        try:
            for content in samples:
                window.chat.add_message("User", content)
            for width in (1280, 840):
                window.resize(width, 900)
                QApplication.processEvents()
                for message in window.chat._messages:
                    label = message.label
                    self.assertAlmostEqual(label.font().pointSizeF(), 12.5)
                    bounds = label.fontMetrics().boundingRect(
                        label.rect().adjusted(0, 0, 0, 100_000),
                        int(Qt.TextFlag.TextWordWrap | Qt.TextFlag.TextExpandTabs),
                        label.text(),
                    )
                    self.assertLessEqual(label.width(), max(24, bounds.width() + 4))
                    self.assertGreaterEqual(label.height(), bounds.height())
                    margins = message.layout().contentsMargins()
                    self.assertEqual(message.width(), label.width() + margins.left() + margins.right())
                    self.assertEqual(label.text(), message._content)
        finally:
            window.close()

    def test_syntax_highlighting_keeps_multiline_state_and_unicode_offsets(self):
        chat = ChatView()
        code = '/* first line\n   second line */\nconst greeting = "Hi 👋"; const count = 42;'
        chat.add_message("Agent", f"```javascript\n{code}\n```")
        block = chat._messages[0]._code_blocks[0]
        block.highlighter.rehighlight()
        document = block.editor.document()
        first_formats = document.firstBlock().layout().formats()
        second_formats = document.findBlockByNumber(1).layout().formats()
        first_comment = first_formats[0].format.foreground().color()
        second_comment = second_formats[0].format.foreground().color()
        self.assertEqual(first_comment, second_comment)
        last_line = code.splitlines()[-1]
        number_start = len(last_line[:last_line.index("42")].encode("utf-16-le")) // 2
        number_format = next(r for r in document.findBlockByNumber(2).layout().formats()
                             if r.start == number_start and r.length == 2)
        self.assertNotEqual(number_format.format.foreground().color(), first_comment)
        self.assertEqual(block.editor.toPlainText(), code)
        block.copy_button.click()
        self.assertEqual(QApplication.clipboard().text(), code)
        chat.close()

    def test_unknown_code_language_remains_readable_and_copyable(self):
        chat = ChatView()
        code = 'hello <world> & "literal"'
        chat.add_message("Agent", f"```unknown-language\n{code}\n```")
        block = chat._messages[0]._code_blocks[0]
        block.highlighter.rehighlight()
        self.assertEqual(block.editor.toPlainText(), code)
        self.assertEqual(block.editor.document().firstBlock().layout().formats(), [])
        block.copy_button.click()
        self.assertEqual(QApplication.clipboard().text(), code)
        chat.close()

    def test_file_read_replies_highlight_using_the_actual_file_type(self):
        from types import SimpleNamespace
        from app.conversation.result_grounding import grounded_text_read_answer

        samples = (
            ("index.HTML", "html", '<!DOCTYPE html>\n<a href="home.html">Home</a>'),
            ("style.css", "css", "header { padding: 20px; color: #ffffff; }"),
            ("script.js", "javascript", 'const title = "Hello"; const count = 42;'),
            ("notes.txt", "text", '<a href="home.html">This is literal text</a>'),
            ("notes.unknown", "text", "Unknown file type stays plain."),
        )
        for filename, language, code in samples:
            with self.subTest(filename=filename):
                call = SimpleNamespace(capability="filesystem.read_text",
                                       arguments={"path": rf"C:\Users\reader\Documents\website\{filename}"})
                result = SimpleNamespace(success=True, output={"text": code})
                answer = grounded_text_read_answer("show the file contents", "I read the file.", [(call, result)])
                chat = ChatView()
                try:
                    chat.add_message("Agent", answer)
                    block = chat._messages[0]._code_blocks[0]
                    self.assertEqual(block.language.text(), language)
                    block.highlighter.rehighlight()
                    colors = set()
                    paragraph = block.editor.document().firstBlock()
                    while paragraph.isValid():
                        formats = paragraph.layout().formats()
                        for item in formats:
                            colors.add(item.format.foreground().color().name())
                        paragraph = paragraph.next()
                    if language == "text":
                        self.assertEqual(colors, set())
                    else:
                        self.assertGreaterEqual(len(colors), 3)
                    block.copy_button.click()
                    self.assertEqual(QApplication.clipboard().text(), code)
                finally:
                    chat.close()

    def test_thinking_dots_start_and_stop(self):
        chat = ChatView()
        chat.set_thinking(True)
        self.assertTrue(chat.thinking_dots.is_running)
        chat.set_thinking(False)
        self.assertFalse(chat.thinking_dots.is_running)
        self.assertTrue(chat.thinking_dots.isHidden())
        chat.close()

    def test_worker_renders_plain_conversation_reply(self):
        class FakeService:
            @staticmethod
            def run(message, activity):
                activity("Thinking...")
                return f"Reply to {message}"

        window = MainWindow(FakeService(), "TEST-HOST")
        window.input.setText("hello")
        window.submit()

        for _ in range(100):
            QApplication.processEvents()
            if window.thread is None:
                break
            QTest.qWait(10)

        self.assertIsNone(window.thread)
        self.assertEqual(window.chat._messages[1].label.text(), "Reply to hello")
        self.assertFalse(window.chat.thinking_dots.is_running)
        window.close()

    def test_stop_calls_conversation_cancellation(self):
        class FakeService:
            cancelled = False

            def cancel_current_task(self):
                self.cancelled = True

        service = FakeService()
        window = MainWindow(service, "TEST-HOST")
        window._set_busy(True)
        window.cancel_current_task()
        self.assertTrue(service.cancelled)
        self.assertFalse(window.stop.isEnabled())
        window._set_busy(False)
        window.close()


if __name__ == "__main__":
    unittest.main()
