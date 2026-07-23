"""Integrated mathematical and electromagnetic laboratory window."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QCloseEvent, QDoubleValidator, QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from graphics.field_scene_widget import FieldSceneWidget
from graphics.surface_widget import SurfaceWidget
from math_engine.expression_parser import ExpressionError, MathExpressionParser
from math_engine.surface_generator import SurfaceGenerator
from physics_engine.dynamics import SimulationMode
from physics_engine.scenarios import load_scenario, save_scenario
from physics_engine.sources import CurrentLoop, StraightWire
from vision.camera_worker import CameraWorker, compensate_mirrored_camera_rotation


class MainWindow(QMainWindow):
    """Coordinate math, fields, camera, gestures, and two-hand interaction."""

    start_camera_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Engilab by Uchitech")
        self.resize(1380, 850)
        self.setMinimumSize(1050, 680)
        self._parser = MathExpressionParser()
        self._generator = SurfaceGenerator()
        self._camera_thread: QThread | None = None
        self._camera_worker: CameraWorker | None = None
        self._camera_running = False
        self._hand_states: dict[str, str] = {}
        self._build_ui()
        self._apply_style()
        self.plot_surface(show_dialog=False)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 10)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        self.scene_stack = QStackedWidget()
        self.surface_widget = SurfaceWidget()
        self.field_scene = FieldSceneWidget()
        self.scene_stack.addWidget(self.surface_widget)
        self.scene_stack.addWidget(self.field_scene)
        splitter.addWidget(self.scene_stack)
        splitter.addWidget(self._build_side_panel())
        splitter.setSizes([970, 390])
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        root.addWidget(splitter)

        self.field_scene.selection_changed.connect(self._load_selected_charge)
        self.field_scene.information_updated.connect(self._show_field_information)
        self.field_scene.interaction_updated.connect(self._show_interaction_states)

    def _build_side_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("sidePanel")
        panel.setMinimumWidth(350)
        panel.setMaximumWidth(460)
        layout = QVBoxLayout(panel)
        title = QLabel("Engilab by Uchitech")
        title.setObjectName("title")
        layout.addWidget(title)
        self.visualization_combo = QComboBox()
        self.visualization_combo.addItems(
            [
                "Superficie matemática",
                "Campo eléctrico",
                "Potencial eléctrico",
                "Campo magnético",
            ]
        )
        self.visualization_combo.currentTextChanged.connect(self._visualization_changed)
        layout.addWidget(QLabel("Visualización"))
        layout.addWidget(self.visualization_combo)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._scroll(self._build_math_controls()), "Matemática")
        self.tabs.addTab(self._scroll(self._build_field_controls()), "Campos")
        self.tabs.addTab(self._scroll(self._build_camera_controls()), "Cámara")
        self.tabs.addTab(self._scroll(self._build_information_panel()), "Información")
        layout.addWidget(self.tabs, 1)
        self.status_label = QLabel("Listo")
        self.status_label.setObjectName("statusLabel")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        return panel

    @staticmethod
    def _scroll(content: QWidget) -> QScrollArea:
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setWidget(content)
        return area

    def _build_math_controls(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        self.expression_input = QLineEdit("sin(sqrt(x**2 + y**2))")
        self.expression_input.returnPressed.connect(self.plot_surface)
        layout.addWidget(QLabel("Función z = f(x, y)"))
        layout.addWidget(self.expression_input)
        form = QFormLayout()
        validator = QDoubleValidator(-1e6, 1e6, 6, self)
        self.xmin_input = self._number_input("-6", validator)
        self.xmax_input = self._number_input("6", validator)
        self.ymin_input = self._number_input("-6", validator)
        self.ymax_input = self._number_input("6", validator)
        form.addRow("xmin", self.xmin_input)
        form.addRow("xmax", self.xmax_input)
        form.addRow("ymin", self.ymin_input)
        form.addRow("ymax", self.ymax_input)
        self.resolution_input = QComboBox()
        self.resolution_input.addItems(["50", "75", "100", "150", "200"])
        self.resolution_input.setCurrentText("100")
        form.addRow("Resolución", self.resolution_input)
        layout.addLayout(form)
        buttons = QHBoxLayout()
        plot = QPushButton("Graficar")
        plot.setObjectName("primaryButton")
        plot.clicked.connect(self.plot_surface)
        reset = QPushButton("Restablecer cámara")
        reset.clicked.connect(self.surface_widget.reset_view)
        buttons.addWidget(plot)
        buttons.addWidget(reset)
        layout.addLayout(buttons)
        layout.addStretch()
        return widget

    def _build_field_controls(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        electric = QGroupBox("Escena eléctrica")
        electric_layout = QVBoxLayout(electric)
        self.scenario_combo = QComboBox()
        self.scenario_combo.addItems(
            [
                "Carga positiva",
                "Carga negativa",
                "Dipolo",
                "Dos positivas",
                "Dos negativas",
                "Cuadrupolo",
                "Tres cargas",
                "Vacío editable",
            ]
        )
        self.scenario_combo.setCurrentText("Dipolo")
        self.scenario_combo.currentTextChanged.connect(self.field_scene.set_scenario)
        electric_layout.addWidget(self.scenario_combo)
        buttons = QGridLayout()
        for text, slot, row, column in (
            ("+ carga", lambda: self.field_scene.add_charge(True), 0, 0),
            ("− carga", lambda: self.field_scene.add_charge(False), 0, 1),
            ("Duplicar", self.field_scene.duplicate_selected, 1, 0),
            ("Eliminar", self.field_scene.delete_selected, 1, 1),
        ):
            button = QPushButton(text)
            button.clicked.connect(slot)
            buttons.addWidget(button, row, column)
        electric_layout.addLayout(buttons)
        layout.addWidget(electric)

        edit = QGroupBox("Carga seleccionada · unidades SI")
        edit_form = QFormLayout(edit)
        self.charge_value = self._spin(-1000, 1000, 1.0, 4)
        self.charge_mass = self._spin(1e-9, 10.0, 1e-6, 9)
        self.charge_x = self._spin(-2.0, 2.0, 0.0, 4)
        self.charge_y = self._spin(-2.0, 2.0, 0.0, 4)
        self.charge_z = self._spin(-2.0, 2.0, 0.0, 4)
        self.charge_fixed = QCheckBox("Fijar carga")
        edit_form.addRow("q [µC]", self.charge_value)
        edit_form.addRow("masa [kg]", self.charge_mass)
        edit_form.addRow("x [m]", self.charge_x)
        edit_form.addRow("y [m]", self.charge_y)
        edit_form.addRow("z [m]", self.charge_z)
        edit_form.addRow(self.charge_fixed)
        apply_charge = QPushButton("Aplicar a selección")
        apply_charge.clicked.connect(self._apply_selected_charge)
        edit_form.addRow(apply_charge)
        layout.addWidget(edit)

        simulation = QGroupBox("Dinámica y visualización")
        sim_form = QFormLayout(simulation)
        self.simulation_combo = QComboBox()
        self.simulation_combo.addItems([mode.value for mode in SimulationMode])
        self.simulation_combo.currentTextChanged.connect(self._simulation_changed)
        self.vectors_check = QCheckBox("Vectores")
        self.vectors_check.setChecked(True)
        self.lines_check = QCheckBox("Líneas de campo")
        self.lines_check.setChecked(True)
        self.potential_check = QCheckBox("Superficie de potencial")
        self.forces_check = QCheckBox("Fuerzas")
        self.forces_check.setChecked(True)
        self.magnitude_check = QCheckBox("Plano/malla de magnitud")
        self.labels_check = QCheckBox("Etiquetas")
        self.labels_check.setChecked(True)
        self.trajectories_check = QCheckBox("Trayectorias")
        self.depth_check = QCheckBox("Profundidad con distancia a cámara")
        self.depth_check.setChecked(True)
        self.camera_lock_check = QCheckBox("Bloquear cámara al manipular")
        self.camera_lock_check.setChecked(True)
        self.momentum_check = QCheckBox("Conservar impulso al soltar")
        self.collisions_check = QCheckBox("Colisiones suaves")
        self.collisions_check.setChecked(True)
        for checkbox in (
            self.vectors_check,
            self.lines_check,
            self.potential_check,
            self.forces_check,
            self.magnitude_check,
            self.labels_check,
            self.trajectories_check,
            self.depth_check,
            self.momentum_check,
            self.collisions_check,
        ):
            checkbox.toggled.connect(self._update_field_options)
            sim_form.addRow(checkbox)
        sim_form.addRow(self.camera_lock_check)
        self.grid_density = QSpinBox()
        self.grid_density.setRange(8, 50)
        self.grid_density.setValue(20)
        self.grid_density.valueChanged.connect(self._update_field_options)
        self.cut_plane = QComboBox()
        self.cut_plane.addItems(["XY", "XZ", "YZ", "3D"])
        self.cut_plane.currentTextChanged.connect(self._update_field_options)
        self.timestep_ms = self._spin(0.5, 20.0, 4.167, 3)
        self.damping = self._spin(0.0, 10.0, 0.8, 3)
        self.softening = self._spin(0.001, 0.2, 0.015, 4)
        for spin in (self.timestep_ms, self.damping, self.softening):
            spin.valueChanged.connect(self._update_field_options)
        sim_form.addRow("Modo", self.simulation_combo)
        sim_form.addRow("Malla", self.grid_density)
        sim_form.addRow("Plano", self.cut_plane)
        sim_form.addRow("dt [ms]", self.timestep_ms)
        sim_form.addRow("Amortiguamiento", self.damping)
        sim_form.addRow("Softening [m]", self.softening)
        layout.addWidget(simulation)

        magnetic = QGroupBox("Fuentes magnéticas")
        magnetic_form = QFormLayout(magnetic)
        self.magnetic_type = QComboBox()
        self.magnetic_type.addItems(["Conductor recto", "Espira", "Dipolo"])
        add_source = QPushButton("Agregar fuente")
        add_source.clicked.connect(
            lambda: self.field_scene.add_magnetic_source(
                self.magnetic_type.currentText()
            )
        )
        self.current_ampere = self._spin(-1000, 1000, 5.0, 3)
        self.loop_radius = self._spin(0.01, 1.0, 0.2, 3)
        self.loop_segments = QSpinBox()
        self.loop_segments.setRange(16, 512)
        self.loop_segments.setValue(96)
        self.moving_charge_check = QCheckBox(
            "Campo de carga móvil (aproximación no relativista)"
        )
        self.moving_charge_check.toggled.connect(self._update_field_options)
        apply_source = QPushButton("Aplicar parámetros")
        apply_source.clicked.connect(self._apply_magnetic_parameters)
        magnetic_form.addRow("Tipo", self.magnetic_type)
        magnetic_form.addRow(add_source)
        magnetic_form.addRow("Corriente [A]", self.current_ampere)
        magnetic_form.addRow("Radio [m]", self.loop_radius)
        magnetic_form.addRow("Segmentos", self.loop_segments)
        magnetic_form.addRow(self.moving_charge_check)
        magnetic_form.addRow(apply_source)
        layout.addWidget(magnetic)

        files = QGridLayout()
        for text, slot, row, column in (
            ("Restablecer escenario", self._reset_scenario, 0, 0),
            ("Restablecer cámara", self.field_scene.reset_view, 0, 1),
            ("Exportar estado", self._export_state, 1, 0),
            ("Importar estado", self._import_state, 1, 1),
        ):
            button = QPushButton(text)
            button.clicked.connect(slot)
            files.addWidget(button, row, column)
        layout.addLayout(files)
        layout.addStretch()
        return widget

    def _build_camera_controls(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        self.camera_label = QLabel("Cámara detenida")
        self.camera_label.setObjectName("cameraView")
        self.camera_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.camera_label.setMinimumSize(310, 230)
        self.camera_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        layout.addWidget(self.camera_label)
        info = QHBoxLayout()
        self.hand_status_label = QLabel("Sin mano detectada")
        self.fps_label = QLabel("FPS: 0.0")
        info.addWidget(self.hand_status_label)
        info.addStretch()
        info.addWidget(self.fps_label)
        layout.addLayout(info)
        self.gesture_status_label = QLabel("Gesto: ninguno")
        layout.addWidget(self.gesture_status_label)
        self.camera_button = QPushButton("Iniciar cámara")
        self.camera_button.clicked.connect(self.toggle_camera)
        layout.addWidget(self.camera_button)
        layout.addStretch()
        return widget

    def _build_information_panel(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        self.field_info_label = QLabel("Sin datos")
        self.field_info_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.field_info_label.setWordWrap(True)
        layout.addWidget(self.field_info_label)
        self.experimental_label = QLabel(
            "Carga en movimiento: modelo no relativista aproximado. "
            "No válido a velocidades relativistas."
        )
        self.experimental_label.setWordWrap(True)
        layout.addWidget(self.experimental_label)
        layout.addStretch()
        return widget

    @staticmethod
    def _number_input(value: str, validator: QDoubleValidator) -> QLineEdit:
        field = QLineEdit(value)
        field.setValidator(validator)
        return field

    @staticmethod
    def _spin(
        minimum: float, maximum: float, value: float, decimals: int
    ) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(decimals)
        spin.setValue(value)
        spin.setKeyboardTracking(False)
        return spin

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background: #171922; color: #e7e9ef; }
            QFrame#sidePanel { background: #20232f; border-radius: 8px; }
            QLabel#title { font-size: 23px; font-weight: 700; color: #84a9ff; }
            QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
                background: #2a2e3c; border: 1px solid #444b62;
                border-radius: 4px; padding: 5px;
            }
            QPushButton {
                background: #34394b; border: 1px solid #4b526b;
                border-radius: 5px; padding: 6px;
            }
            QPushButton:hover { background: #414861; }
            QPushButton#primaryButton { background: #3569d4; }
            QLabel#cameraView { background: #101219; border: 1px solid #3c4256; }
            QLabel#statusLabel { color: #aeb5c7; padding: 3px; }
            QGroupBox { border: 1px solid #3d4358; margin-top: 9px; padding-top: 9px; }
            QGroupBox::title { subcontrol-origin: margin; left: 7px; }
            """
        )

    def plot_surface(self, _checked: bool = False, show_dialog: bool = True) -> None:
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

    def _visualization_changed(self, mode: str) -> None:
        mathematical = mode == "Superficie matemática"
        self.scene_stack.setCurrentIndex(0 if mathematical else 1)
        if not mathematical:
            self.field_scene.set_visualization(mode)
            self.tabs.setCurrentIndex(1)

    def _simulation_changed(self, mode: str) -> None:
        self.field_scene.simulation_mode = SimulationMode(mode)
        if mode == SimulationMode.PAUSED.value:
            for charge in self.field_scene.charges:
                charge.velocity[:] = 0.0

    def _update_field_options(self, _value: object = None) -> None:
        scene = self.field_scene
        scene.show_vectors = self.vectors_check.isChecked()
        scene.show_lines = self.lines_check.isChecked()
        scene.show_potential = self.potential_check.isChecked() or (
            self.visualization_combo.currentText() == "Potencial eléctrico"
        )
        scene.show_forces = self.forces_check.isChecked()
        scene.show_magnitude_plane = self.magnitude_check.isChecked()
        scene.show_moving_charge_field = self.moving_charge_check.isChecked()
        scene.show_labels = self.labels_check.isChecked()
        scene.show_trajectories = self.trajectories_check.isChecked()
        scene.grid_density = self.grid_density.value()
        scene.cut_plane = self.cut_plane.currentText()
        scene.loop_segments = self.loop_segments.value()
        scene.hand_controller.config = replace(
            scene.hand_controller.config,
            depth_enabled=self.depth_check.isChecked(),
            release_momentum_fraction=(
                0.65 if self.momentum_check.isChecked() else 0.0
            ),
        )
        scene.dynamics_config = replace(
            scene.dynamics_config,
            timestep_s=self.timestep_ms.value() / 1000.0,
            damping_per_second=self.damping.value(),
            softening_m=self.softening.value(),
            collisions_enabled=self.collisions_check.isChecked(),
            release_momentum_fraction=0.65 if self.momentum_check.isChecked() else 0.0,
        )
        scene.scale = replace(scene.scale, softening_m=self.softening.value())
        scene.dirty.fields()
        scene._update_visibility()

    def _load_selected_charge(self, selected_ids: list[str]) -> None:
        if not selected_ids:
            return
        charge = next(
            (item for item in self.field_scene.charges if item.id == selected_ids[-1]),
            None,
        )
        if charge is None:
            return
        self.charge_value.setValue(charge.charge_coulomb * 1e6)
        self.charge_mass.setValue(charge.mass_kg)
        self.charge_x.setValue(charge.position[0])
        self.charge_y.setValue(charge.position[1])
        self.charge_z.setValue(charge.position[2])
        self.charge_fixed.setChecked(charge.fixed)

    def _apply_selected_charge(self) -> None:
        selected = set(self.field_scene.selected_charge_ids)
        for charge in self.field_scene.charges:
            if charge.id in selected:
                charge.charge_coulomb = self.charge_value.value() * 1e-6
                charge.mass_kg = self.charge_mass.value()
                charge.position[:] = (
                    self.charge_x.value(),
                    self.charge_y.value(),
                    self.charge_z.value(),
                )
                charge.fixed = self.charge_fixed.isChecked()
        self.field_scene.dirty.geometry_dirty = True
        self.field_scene.dirty.fields()

    def _apply_magnetic_parameters(self) -> None:
        for source in self.field_scene.magnetic_sources:
            if isinstance(source, (StraightWire, CurrentLoop)):
                source.current_ampere = self.current_ampere.value()
            if isinstance(source, CurrentLoop):
                source.radius_m = self.loop_radius.value()
        self.field_scene.loop_segments = self.loop_segments.value()
        self.field_scene._sync_sources()
        self.field_scene.dirty.magnetic_field_dirty = True

    def _reset_scenario(self) -> None:
        self.field_scene.set_scenario(self.scenario_combo.currentText())

    def _export_state(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar escenario", "engilab-scene.json", "JSON (*.json)"
        )
        if path:
            try:
                save_scenario(path, self.field_scene.export_state())
                self.status_label.setText(f"Escenario guardado en {path}")
            except (OSError, ValueError, TypeError) as exc:
                QMessageBox.warning(self, "Exportación", str(exc))

    def _import_state(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Importar escenario", "", "JSON (*.json)"
        )
        if path:
            try:
                self.field_scene.import_state(load_scenario(path))
                self.visualization_combo.setCurrentText(self.field_scene.visualization)
                self.status_label.setText(f"Escenario cargado desde {path}")
            except (OSError, ValueError, TypeError, KeyError) as exc:
                QMessageBox.warning(self, "Importación", str(exc))

    def _show_field_information(self, data: dict[str, object]) -> None:
        selected = data.get("selected")
        if selected is None:
            selected_text = "ninguna"
        else:
            force = np.asarray(data["force"])
            selected_text = (
                f"{selected.id[:8]}\n"
                f"posición: {np.array2string(selected.position, precision=3)} m\n"
                f"q: {selected.charge_coulomb:.4g} C\n"
                f"masa: {selected.mass_kg:.4g} kg\n"
                f"velocidad: {np.linalg.norm(selected.velocity):.3g} m/s\n"
                f"|F|: {np.linalg.norm(force):.3g} N"
            )
        distance = data.get("distance")
        distance_text = "—" if distance is None else f"{float(distance):.4g} m"
        hands = ", ".join(f"{key}: {value}" for key, value in self._hand_states.items())
        cursor_fields = data.get("cursor_fields", {})
        cursor_text = ", ".join(
            f"{key}: {value:.3g} N/C" for key, value in cursor_fields.items()
        )
        self.field_info_label.setText(
            f"Cargas: {data['count']}\n"
            f"Seleccionada: {selected_text}\n\n"
            f"Energía potencial: {float(data['energy']):.4g} J\n"
            f"Distancia seleccionadas: {distance_text}\n"
            f"Campo: {float(data['field_hz']):.1f} Hz\n"
            f"Simulación: {float(data['simulation_hz']):.1f} Hz\n"
            f"Cámara: {self.fps_label.text()}\n"
            f"Manos: {hands or 'sin tracking'}\n"
            f"Campo bajo cursor: {cursor_text or '—'}"
        )

    def _show_interaction_states(self, states: dict[str, str]) -> None:
        self._hand_states = states

    def toggle_camera(self) -> None:
        self.stop_camera() if self._camera_running else self.start_camera()

    def start_camera(self) -> None:
        if self._camera_thread is not None:
            return
        self._camera_thread = QThread(self)
        self._camera_worker = CameraWorker()
        self._camera_worker.moveToThread(self._camera_thread)
        self.start_camera_requested.connect(self._camera_worker.start)
        self._camera_worker.frame_ready.connect(self._show_camera_frame)
        self._camera_worker.hand_status_changed.connect(self._show_hand_status)
        self._camera_worker.hands_ready.connect(self._update_hands)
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
        if self._camera_worker is not None:
            self.status_label.setText("Deteniendo cámara…")
            self.camera_button.setEnabled(False)
            self._camera_worker.stop()

    def _show_camera_frame(self, image: QImage) -> None:
        pixmap = QPixmap.fromImage(image).scaled(
            self.camera_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.camera_label.setPixmap(pixmap)

    def _show_hand_status(self, detected: bool) -> None:
        self.hand_status_label.setText(
            "Mano(s) detectada(s)" if detected else "Sin mano detectada"
        )

    def _update_hands(self, hands: object) -> None:
        if self.scene_stack.currentIndex() == 1 and isinstance(hands, list):
            self.field_scene.update_hands(hands)

    def _show_fps(self, fps: float) -> None:
        self.fps_label.setText(f"FPS: {fps:.1f}")

    def _apply_gesture(self, name: str, delta_x: float, delta_y: float) -> None:
        labels = {
            "rotate": "Rotación",
            "zoom": "Zoom",
            "fist": "Puño cerrado · mantén 1 s para restablecer",
            "reset": "Vista restablecida",
            "none": "Ninguno",
        }
        self.gesture_status_label.setText(f"Gesto: {labels.get(name, name)}")
        if (
            self.scene_stack.currentIndex() == 1
            and self.camera_lock_check.isChecked()
            and self.field_scene.camera_manipulation_blocked
        ):
            return
        target = (
            self.surface_widget
            if self.scene_stack.currentIndex() == 0
            else self.field_scene
        )
        if name == "rotate":
            rotation_x, rotation_y = compensate_mirrored_camera_rotation(
                delta_x, delta_y
            )
            target.rotate_by_gesture(rotation_x, rotation_y)
        elif name == "zoom":
            target.zoom_by_gesture(delta_y)
        elif name == "reset":
            target.reset_view()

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
        self.field_scene.stop()
        if self._camera_worker is not None:
            self._camera_worker.stop()
        if self._camera_thread is not None:
            self._camera_thread.quit()
            if not self._camera_thread.wait(3000):
                event.ignore()
                self.status_label.setText("Esperando a que la cámara se cierre…")
                return
        event.accept()
