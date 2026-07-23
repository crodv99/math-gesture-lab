"""Qt application bootstrap."""

import sys

from PySide6.QtWidgets import QApplication

from app.main_window import MainWindow


def run() -> int:
    """Create and run the desktop application."""
    application = QApplication.instance() or QApplication(sys.argv)
    application.setApplicationName("Engilab by Uchitech")
    window = MainWindow()
    window.show()
    return application.exec()
