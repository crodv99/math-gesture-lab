"""Main window and user interaction for Math Gesture Lab."""

from __future__ import annotations

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QCloseEvent, QDoubleValidator, QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from graphics.surface_widget import SurfaceWidget
from math_engine.expression_parser import ExpressionError, MathExpressionParser
from math_engine.surface_generator import SurfaceGenerator
from vision.camera_worker import CameraWorker


class MainWindow(QMainWindow):
    """Coordinate math controls, OpenGL visualization, and camera thread."""

    start_camera_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Math Gesture Lab")
        self.resize(1200, 750)
        self.setMinimumSize(900, 600)
        self._parser = MathExpressionParser()
        self._generator = SurfaceGenerator()
        self._camera_thread: QThread | None = None
        self._camera_worker: CameraWorker | None = None
        self._camera_running = False
        self._build_ui()
        self._apply_style()
        self.plot_surface(show_dialog=False)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(12, 12, 12, 12)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.surface_widget = SurfaceWidget()
        splitter.addWidget(self.surface_widget)
        splitter.addWidget(self._build_side_panel())
        splitter.setSizes([850, 330])
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        root.addWidget(splitter)

    def _build_side_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("sidePanel")
        panel.setMinimumWidth(300)
        panel.setMaximumWidth(390)
        layout = QVBoxLayout(panel)

        title = QLabel("Math Gesture Lab")
        title.setObjectName("title")
        subtitle = QLabel("Superficie z = f(x, y)")
        subtitle.setObjectName("subtitle")
        layout.addWidget(title)
        layout.addWidget(subtitle)

        self.expression_input = QLineEdit("sin(sqrt(x**2 + y**2))")
        self.expression_input.setPlaceholderText("Ej.: sin(x) * cos(y)")
        self.expression_input.returnPressed.connect(self.plot_surface)
        layout.addWidget(QLabel("Función"))
        layout.addWidget(self.expression_input)

        domain_form = QFormLayout()
        validator = QDoubleValidator(-1e6, 1e6, 6, self)
        self.xmin_input = self._number_input("-6", validator)
        self.xmax_input = self._number_input("6", validator)
        self.ymin_input = self._number_input("-6", validator)
        self.ymax_input = self._number_input("6", validator)
        domain_form.addRow("xmin", self.xmin_input)
        domain_form.addRow("xmax", self.xmax_input)
        domain_form.addRow("ymin", self.ymin_input)
        domain_form.addRow("ymax", self.ymax_input)
        self.resolution_input = QComboBox()
        self.resolution_input.addItems(["50", "75", "100", "150", "200"])
        self.resolution_input.setCurrentText("100")
        domain_form.addRow("Resolución", self.resolution_input)
        layout.addLayout(domain_form)

        plot_buttons = QHBoxLayout()
        plot_button = QPushButton("Graficar")
        plot_button.setObjectName("primaryButton")
        plot_button.clicked.connect(self.plot_surface)
        reset_button = QPushButton("Restablecer vista")
        reset_button.clicked.connect(self.surface_widget.reset_view)
        plot_buttons.addWidget(plot_button)
        plot_buttons.addWidget(reset_button)
        layout.addLayout(plot_buttons)

        layout.addWidget(self._separator())
        camera_title = QLabel("Cámara y detección")
        camera_title.setObjectName("sectionTitle")
        layout.addWidget(camera_title)

        self.camera_label = QLabel("Cámara detenida")
        self.camera_label.setObjectName("cameraView")
        self.camera_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.camera_label.setMinimumSize(280, 190)
        self.camera_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        layout.addWidget(self.camera_label)

        camera_info = QHBoxLayout()
        self.hand_status_label = QLabel("Sin mano detectada")
        self.fps_label = QLabel("FPS: 0.0")
        camera_info.addWidget(self.hand_status_label)
        camera_info.addStretch()
        camera_info.addWidget(self.fps_label)
        layout.addLayout(camera_info)

        self.gesture_status_label = QLabel("Gesto: ninguno")
        self.gesture_status_label.setObjectName("gestureStatus")
        layout.addWidget(self.gesture_status_label)

        self.camera_button = QPushButton("Iniciar cámara")
        self.camera_button.clicked.connect(self.toggle_camera)
        layout.addWidget(self.camera_button)
        layout.addWidget(self._separator())

        self.status_label = QLabel("Listo")
        self.status_label.setObjectName("statusLabel")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        return panel

    @staticmethod
    def _number_input(value: str, validator: QDoubleValidator) -> QLineEdit:
        field = QLineEdit(value)
        field.setValidator(validator)
        return field

    @staticmethod
    def _separator() -> QFrame:
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setFrameShadow(QFrame.Shadow.Sunken)
        return line

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background: #171922; color: #e7e9ef; }
            QFrame#sidePanel { background: #20232f; border-radius: 8px; }
            QLabel#title { font-size: 24px; font-weight: 700; color: #84a9ff; }
            QLabel#subtitle { color: #aeb5c7; margin-bottom: 8px; }
            QLabel#sectionTitle { font-size: 16px; font-weight: 600; }
            QLineEdit, QComboBox {
                background: #2a2e3c; border: 1px solid #444b62;
                border-radius: 4px; padding: 6px;
            }
            QPushButton {
                background: #34394b; border: 1px solid #4b526b;
                border-radius: 5px; padding: 7px 9px;
            }
            QPushButton:hover { background: #414861; }
            QPushButton#primaryButton { background: #3569d4; border-color: #4c7ee5; }
            QLabel#cameraView {
                background: #101219; border: 1px solid #3c4256; border-radius: 5px;
            }
            QLabel#statusLabel { color: #aeb5c7; padding-top: 4px; }
            """
        )

    def plot_surface(self, _checked: bool = False, show_dialog: bool = True) -> None:
        """Parse the controls, build a mesh, and update the OpenGL item."""
        try:
            function = self._parser.to_numpy_function(self.expression_input.text())
            data = self._generator.generate(
                function,
                float(self.xmin_input.text()),
                float(self.xmax_input.text()),
                float(self.ymin_input.text()),
                float(self.ymax_input.text()),
                int(self.resolution_input.currentText()),
            )
            self.surface_widget.update_surface(data)
            self.status_label.setText(
                f"Superficie actualizada ({data.z.shape[0]} × {data.z.shape[1]})."
            )
        except (ExpressionError, ValueError, TypeError) as exc:
            self.status_label.setText(f"Error: {exc}")
            if show_dialog:
                QMessageBox.warning(self, "No se pudo graficar", str(exc))

    def toggle_camera(self) -> None:
        """Start a new camera thread or request the active one to stop."""
        if self._camera_running:
            self.stop_camera()
        else:
            self.start_camera()

    def start_camera(self) -> None:
        """Create and start the camera worker thread."""
        if self._camera_thread is not None:
            return
        self._camera_thread = QThread(self)
        self._camera_worker = CameraWorker()
        self._camera_worker.moveToThread(self._camera_thread)
        self.start_camera_requested.connect(self._camera_worker.start)
        self._camera_worker.frame_ready.connect(self._show_camera_frame)
        self._camera_worker.hand_status_changed.connect(self._show_hand_status)
        self._camera_worker.gesture_updated.connect(self._apply_gesture)
        self._camera_worker.fps_updated.connect(self._show_fps)
        self._camera_worker.error_occurred.connect(self._camera_error)
        self._camera_worker.finished.connect(self._camera_finished)
        self._camera_worker.finished.connect(self._camera_thread.quit)
        self._camera_thread.finished.connect(self._cleanup_camera_thread)
        self._camera_thread.start()
        self._camera_running = True
        self.camera_button.setText("Detener cámara")
        self.status_label.setText("Iniciando cámara…")
        self.start_camera_requested.emit()

    def stop_camera(self) -> None:
        """Request a prompt worker shutdown without blocking the GUI."""
        if self._camera_worker is not None:
            self.status_label.setText("Deteniendo cámara…")
            self.camera_button.setEnabled(False)
            self._camera_worker.stop()

    def _show_camera_frame(self, image: QImage) -> None:
        pixmap = QPixmap.fromImage(image)
        pixmap = pixmap.scaled(
            self.camera_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.camera_label.setPixmap(pixmap)

    def _show_hand_status(self, detected: bool) -> None:
        self.hand_status_label.setText(
            "Mano detectada" if detected else "Sin mano detectada"
        )

    def _show_fps(self, fps: float) -> None:
        self.fps_label.setText(f"FPS: {fps:.1f}")

    def _apply_gesture(self, name: str, delta_x: float, delta_y: float) -> None:
        labels = {
            "rotate": "Palma abierta · rotación",
            "zoom": "Pinza · zoom",
            "fist": "Puño · mantén para restablecer",
            "reset": "Vista restablecida",
            "none": "Ninguno",
        }
        self.gesture_status_label.setText(f"Gesto: {labels.get(name, name)}")
        if name == "rotate":
            self.surface_widget.rotate_by_gesture(delta_x, delta_y)
        elif name == "zoom":
            self.surface_widget.zoom_by_gesture(delta_y)
        elif name == "reset":
            self.surface_widget.reset_view()

    def _camera_error(self, message: str) -> None:
        self.status_label.setText(message)
        QMessageBox.warning(self, "Cámara", message)

    def _camera_finished(self) -> None:
        self._camera_running = False
        self.camera_button.setText("Iniciar cámara")
        self.camera_button.setEnabled(True)
        self.camera_label.clear()
        self.camera_label.setText("Cámara detenida")
        self.hand_status_label.setText("Sin mano detectada")
        self.gesture_status_label.setText("Gesto: ninguno")
        self.fps_label.setText("FPS: 0.0")

    def _cleanup_camera_thread(self) -> None:
        if self._camera_worker is not None:
            self._camera_worker.deleteLater()
        if self._camera_thread is not None:
            self._camera_thread.deleteLater()
        self._camera_worker = None
        self._camera_thread = None

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        """Stop capture and wait briefly so the device is released."""
        if self._camera_worker is not None:
            self._camera_worker.stop()
        if self._camera_thread is not None:
            self._camera_thread.quit()
            if not self._camera_thread.wait(3000):
                event.ignore()
                self.status_label.setText("Esperando a que la cámara se cierre…")
                return
        event.accept()
