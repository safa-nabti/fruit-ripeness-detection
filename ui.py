"""Interface graphique de FruitInsight (PyQt5 + matplotlib).

Le traitement d'image est délégué au module `processing`.
"""
import sys
import cv2
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QPushButton, QLabel, QFileDialog, 
                             QComboBox, QGroupBox, QGridLayout, QFrame)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QImage, QPixmap
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

import processing


class FruitMaturityDetector(QMainWindow):
    def __init__(self):
        super().__init__()
        self.image = None
        self.image_hsv = None
        self.fruit_mask = None
        self.mask_fruit_type = None  # type de fruit pour lequel `fruit_mask` a été calculé
        self.fruit_type = "tomate"
        self.rot_mask = None
        self.detection_mode = "maturity"  # "maturity" ou "rot"
        self.initUI()
        
    def initUI(self):
        self.setWindowTitle("FruitInsight - Analyse de Maturité")
        self.setGeometry(100, 100, 1500, 900)
        
        # Thème sombre moderne (Style type Vercel/Dashboard)
        self.setStyleSheet("""
            QMainWindow { background-color: #0a0a0a; }
            QWidget { background-color: #0a0a0a; color: #ededed; font-family: 'Segoe UI', sans-serif; }
            QGroupBox { 
                border: 1px solid #333; 
                border-radius: 8px; 
                margin-top: 15px; 
                font-weight: bold; 
                text-transform: uppercase;
                font-size: 11px;
                color: #888;
                background-color: #111;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            QPushButton { 
                background-color: #ededed; 
                color: #000; 
                border: none; 
                border-radius: 6px; 
                padding: 12px; 
                font-weight: 600;
                font-size: 13px;
            }
            QPushButton:hover { background-color: #ccc; }
            QPushButton:disabled { background-color: #333; color: #666; }
            QPushButton#analyze_btn { background-color: #0070f3; color: white; }
            QPushButton#analyze_btn:hover { background-color: #0060df; }
            QComboBox { 
                background-color: #1a1a1a; 
                border: 1px solid #333; 
                border-radius: 4px; 
                padding: 8px; 
                color: #fff;
            }
            QLabel { color: #ededed; }
            #image_container { 
                background-color: #000; 
                border: 1px solid #333; 
                border-radius: 12px;
            }
            #result_card {
                background-color: #111;
                border: 1px solid #333;
                border-radius: 12px;
                padding: 15px;
            }
        """)

        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout()
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(25)
        main_widget.setLayout(main_layout)
        
        # Panneau gauche
        left_panel = QVBoxLayout()
        left_panel.setSpacing(15)
        
        # En-tête (logo / titre)
        header_label = QLabel("FRUITINSIGHT")
        header_label.setStyleSheet("font-size: 24px; font-weight: 800; letter-spacing: -1px; color: #fff; margin-bottom: 10px;")
        left_panel.addWidget(header_label)

        # Configuration
        config_group = QGroupBox("Configuration")
        config_layout = QGridLayout()
        
        self.fruit_combo = QComboBox()
        self.fruit_combo.addItems(["Tomate", "Orange", "Mangue"])
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Maturité", "Pourriture"])
        
        config_layout.addWidget(QLabel("Fruit"), 0, 0)
        config_layout.addWidget(self.fruit_combo, 0, 1)
        config_layout.addWidget(QLabel("Analyse"), 1, 0)
        config_layout.addWidget(self.mode_combo, 1, 1)
        config_group.setLayout(config_layout)
        left_panel.addWidget(config_group)
        
        # Actions
        actions_group = QGroupBox("Actions")
        actions_layout = QVBoxLayout()
        self.load_btn = QPushButton("📁  Charger l'image")
        self.analyze_btn = QPushButton("🔍  Lancer l'analyse")
        self.analyze_btn.setObjectName("analyze_btn")
        self.reset_btn = QPushButton("🔄  Réinitialiser")
        self.reset_btn.setStyleSheet("background-color: transparent; color: #888; border: 1px solid #333;")
        
        actions_layout.addWidget(self.load_btn)
        actions_layout.addWidget(self.analyze_btn)
        actions_layout.addWidget(self.reset_btn)
        actions_group.setLayout(actions_layout)
        left_panel.addWidget(actions_group)

        # Aperçu Image
        self.image_container = QFrame()
        self.image_container.setObjectName("image_container")
        image_vbox = QVBoxLayout(self.image_container)
        self.image_label = QLabel("Aperçu de la source")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("color: #444; font-weight: 500;")
        image_vbox.addWidget(self.image_label)
        left_panel.addWidget(self.image_container)

        # Résultats Dynamiques
        self.result_card = QFrame()
        self.result_card.setObjectName("result_card")
        self.result_layout = QVBoxLayout(self.result_card)
        self.result_title = QLabel("RÉSULTATS")
        self.result_title.setStyleSheet("color: #888; font-size: 10px; font-weight: bold;")
        self.result_text = QLabel("Prêt pour l'analyse")
        self.result_text.setStyleSheet("font-size: 18px; font-weight: 700; color: #fff;")
        self.result_desc = QLabel("Chargez une image pour commencer")
        self.result_desc.setWordWrap(True)
        self.result_desc.setStyleSheet("color: #888; font-size: 12px;")
        
        self.result_layout.addWidget(self.result_title)
        self.result_layout.addWidget(self.result_text)
        self.result_layout.addWidget(self.result_desc)
        left_panel.addWidget(self.result_card)
        
        left_panel.addStretch()
        
        # Panneau droit (Graphiques)
        right_panel = QVBoxLayout()
        graph_container = QFrame()
        graph_container.setStyleSheet("background-color: #000; border: 1px solid #333; border-radius: 12px;")
        graph_layout = QVBoxLayout(graph_container)
        
        self.figure = Figure(facecolor='#000000', edgecolor='none')
        self.canvas = FigureCanvas(self.figure)
        graph_layout.addWidget(self.canvas)
        
        right_panel.addWidget(graph_container)
        
        main_layout.addLayout(left_panel, 1)
        main_layout.addLayout(right_panel, 2)
        
        # Connections
        self.fruit_combo.currentTextChanged.connect(self.on_fruit_changed)
        self.mode_combo.currentTextChanged.connect(self.on_mode_changed)
        self.load_btn.clicked.connect(self.load_image)
        self.analyze_btn.clicked.connect(self.analyze)
        self.reset_btn.clicked.connect(self.reset)
        self.analyze_btn.setEnabled(False)
        
    def on_fruit_changed(self, fruit):
        self.fruit_type = fruit.lower()
        if self.image is not None:
            self.analyze()
    
    def on_mode_changed(self, mode):
        self.detection_mode = "rot" if mode == "Pourriture" else "maturity"
        if self.image is not None:
            self.analyze()

    def load_image(self):
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Charger une Image", "",
            "Images (*.png *.jpg *.jpeg *.bmp)"
        )

        if file_name:
            self.image = cv2.imread(file_name)
            if self.image is not None:
                self.image_hsv = cv2.cvtColor(self.image, cv2.COLOR_BGR2HSV)
                self.fruit_mask = None  # calculé à la demande (voir ensure_mask)
                self.rot_mask = None
                self.display_image(self.image)
                self.analyze_btn.setEnabled(True)
                self.figure.clear()
                self.canvas.draw()
                self.clear_result("Cliquez sur « Lancer l'analyse »")

    def display_image(self, image):
        # Redimensionner l'image pour l'affichage
        height, width = image.shape[:2]
        max_size = 400

        if height > max_size or width > max_size:
            scale = min(max_size / height, max_size / width)
            new_width = int(width * scale)
            new_height = int(height * scale)
            image = cv2.resize(image, (new_width, new_height))

        # Convertir BGR en RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Convertir en QImage
        height, width, channel = image_rgb.shape
        bytes_per_line = 3 * width
        q_image = QImage(image_rgb.data, width, height, bytes_per_line, QImage.Format_RGB888)

        # Afficher
        self.image_label.setPixmap(QPixmap.fromImage(q_image))

    def ensure_mask(self):
        """Calcule le masque du fruit, ou réutilise celui déjà calculé pour ce type de fruit."""
        if self.fruit_mask is None or self.mask_fruit_type != self.fruit_type:
            QApplication.setOverrideCursor(Qt.WaitCursor)  # la segmentation peut prendre quelques secondes
            try:
                self.fruit_mask = processing.remove_background(self.image, self.fruit_type)
            finally:
                QApplication.restoreOverrideCursor()
            self.mask_fruit_type = self.fruit_type
        return self.fruit_mask

    def analyze(self):
        if self.image is None:
            return

        if self.detection_mode == "rot":
            self.analyze_rot_detection()
        else:
            self.analyze_maturity()

    def analyze_maturity(self):
        if self.image is None:
            return
        self.ensure_mask()
        self.figure.clear()
        plt.rcParams.update({'text.color': "#888", 'axes.labelcolor': "#888"})

        # Configuration commune
        def setup_ax(ax, title):
            ax.set_facecolor('#000')
            ax.set_title(title, color='#fff', fontsize=11, fontweight='bold', pad=10)
            ax.tick_params(colors='#555', labelsize=8)
            for spine in ax.spines.values():
                spine.set_color('#222')
            ax.grid(True, color='#111', linestyle='--')

        # RGB
        ax1 = self.figure.add_subplot(3, 1, 1)
        for i, (col, lbl) in enumerate(zip(['#0070f3', '#10b981', '#ef4444'], ['Bleu', 'Vert', 'Rouge'])):
            hist = cv2.calcHist([self.image], [i], self.fruit_mask, [256], [0, 256])
            ax1.plot(hist, color=col, label=lbl, linewidth=1.5)
        setup_ax(ax1, 'DISTRIBUTION RGB')
        ax1.legend(frameon=False, fontsize=8)

        # Teinte (Hue)
        ax2 = self.figure.add_subplot(3, 1, 2)
        h_hist = cv2.calcHist([self.image_hsv], [0], self.fruit_mask, [180], [0, 180])
        ax2.fill_between(range(180), h_hist.flatten(), color='#f59e0b', alpha=0.2)
        ax2.plot(h_hist, color='#f59e0b', linewidth=1.5)
        setup_ax(ax2, 'ANALYSE DE TEINTE (HUE)')

        # Saturation / Valeur
        ax3 = self.figure.add_subplot(3, 1, 3)
        s_hist = cv2.calcHist([self.image_hsv], [1], self.fruit_mask, [256], [0, 256])
        v_hist = cv2.calcHist([self.image_hsv], [2], self.fruit_mask, [256], [0, 256])
        ax3.plot(s_hist, color='#8b5cf6', label='Saturation', alpha=0.8)
        ax3.plot(v_hist, color='#6b7280', label='Valeur', alpha=0.8)
        setup_ax(ax3, 'SATURATION ET LUMINOSITÉ')
        ax3.legend(frameon=False, fontsize=8)

        self.figure.tight_layout(pad=3.0)
        self.canvas.draw()
        self.display_result(processing.detect_maturity(self.image, self.fruit_mask, self.fruit_type))

    def analyze_rot_detection(self):
        """
        Analyse et visualise les zones de pourriture
        """
        if self.image is None:
            return

        self.ensure_mask()
        self.rot_mask = processing.detect_rot(self.image, self.fruit_mask)

        self.figure.clear()

        # Image originale
        ax1 = self.figure.add_subplot(2, 2, 1)
        image_rgb = cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)
        ax1.imshow(image_rgb)
        ax1.set_title('Image Originale', fontsize=12, fontweight='bold')
        ax1.axis('off')

        # Masque de zones grises/brunes
        ax2 = self.figure.add_subplot(2, 2, 2)
        ax2.imshow(self.rot_mask, cmap='gray')
        ax2.set_title('Zones de Pourriture Détectées', fontsize=12, fontweight='bold')
        ax2.axis('off')

        # Visualisation avec contours
        ax3 = self.figure.add_subplot(2, 2, 3)
        overlay = image_rgb.copy()
        rot_contours = cv2.findContours(self.rot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(overlay, rot_contours, -1, (255, 0, 0), 2)
        ax3.imshow(overlay)
        ax3.set_title('Contours des Zones Pourries', fontsize=12, fontweight='bold')
        ax3.axis('off')

        # Histogramme de saturation (indicateur de pourriture)
        ax4 = self.figure.add_subplot(2, 2, 4)
        if self.image_hsv is not None:
            s_hist = cv2.calcHist([self.image_hsv], [1], self.fruit_mask, [256], [0, 256])
            ax4.plot(s_hist, color='purple', label='Saturation')
            ax4.fill_between(range(256), s_hist.flatten(), alpha=0.3, color='purple')
            ax4.set_title('Histogramme de Saturation', fontsize=12, fontweight='bold')
            ax4.set_xlabel('Valeur de Saturation')
            ax4.set_ylabel('Nombre de pixels')
            ax4.legend()
            ax4.grid(True, alpha=0.3)

        self.figure.tight_layout()
        self.canvas.draw()

        # Analyse de sévérité
        self.display_result(processing.analyze_rot_severity(self.rot_mask, self.fruit_mask))

    def display_result(self, res):
        color = res.get('color', '#ededed')
        level = res.get('level', 'N/A')
        percentage = res.get('percentage', 0)
        desc = res.get('description', '')

        # Fond translucide de la couleur du résultat (QColor évite l'ambiguïté #RRGGBBAA / #AARRGGBB)
        c = QColor(color)
        self.result_text.setText(f"{level} • {percentage}%")
        self.result_text.setStyleSheet(f"font-size: 18px; font-weight: 700; color: {color};")
        self.result_desc.setText(desc)
        self.result_card.setStyleSheet(
            f"#result_card {{ border: 1px solid rgba({c.red()},{c.green()},{c.blue()},90); "
            f"background-color: rgba({c.red()},{c.green()},{c.blue()},25); border-radius: 12px; }}"
        )

    def clear_result(self, message):
        """Remet la carte de résultat à l'état neutre (évite d'afficher un ancien résultat)."""
        self.result_text.setText("Prêt pour l'analyse")
        self.result_text.setStyleSheet("font-size: 18px; font-weight: 700; color: #fff;")
        self.result_desc.setText(message)
        self.result_card.setStyleSheet("")

    def reset(self):
        """
        Réinitialise l'application
        """
        self.image = None
        self.image_hsv = None
        self.fruit_mask = None
        self.mask_fruit_type = None
        self.rot_mask = None
        self.image_label.clear()
        self.image_label.setText("Aucune image chargée")
        self.analyze_btn.setEnabled(False)
        self.figure.clear()
        self.canvas.draw()
        self.clear_result("Aucune analyse effectuée")


def main():
    app = QApplication(sys.argv)
    window = FruitMaturityDetector()
    window.show()
    sys.exit(app.exec_())
