import os
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from collections import deque, defaultdict
import threading
import shutil
from PIL import Image, ImageTk

# --- UI/Toolkit ---
import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk

# =============================
#   ESTILO E CONFIG DA INTERFACE
# =============================
STYLE_CONFIG = {
    "dark_bg": "#0F1115",
    "medium_bg": "#141821",
    "light_bg": "#1C2230",
    "hover_bg": "#2A3244",
    "text_color": "#D7DBE7",
    "muted_text": "#9AA1B4",
    "accent_color_primary": "#61AFEF",      # Azul
    "accent_color_secondary": "#98C379",    # Verde
    "accent_color_tertiary": "#E06C75",     # Vermelho/Salmão
    "accent_warning": "#E5C07B",            # Amarelo
    "font_family": "Segoe UI",
}

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")  # base; sobrescrevemos cores por widget

# Pequeno helper para padronizar botões
def make_button(parent, text, command, color, state="normal", icon=None, width=140):
    return ctk.CTkButton(
        parent,
        text=text,
        command=command,
        state=state,
        corner_radius=14,
        height=42,
        width=width,
        fg_color=color,
        hover_color=STYLE_CONFIG["hover_bg"],
        text_color="white",
        font=(STYLE_CONFIG["font_family"], 13, "bold"),
    )

class TrafficAnalyzerDesktop:
    def __init__(self, root: ctk.CTk):
        self.root = root
        self.root.title("🚦 Traffic Analyzer Pro - Direcional (Otimizado para Carros Pequenos)")
        self.root.geometry("1280x800")
        self.root.minsize(1100, 720)
        self.root.configure(bg=STYLE_CONFIG["dark_bg"])  # background geral

        # --- Estado da Aplicação ---
        self.model = None
        self.video_path = None
        self.processing = False
        self.processing_thread = None
        self.is_drawing = False
        self.line_start_point = None
        self.current_preview_frame = None

        # 🚀 OTIMIZAÇÕES PARA CARROS PEQUENOS
        self.processing_resolution = (1920, 1080)  # Full HD para preservar detalhes
        self.confidence_threshold = 0.15  # Muito mais sensível (era 0.4)
        self.detection_classes = [0, 1, 2, 3, 5, 7, 14]  # Expandido: person, bicycle, car, motorcycle, bus, truck, bird
        self.iou_threshold = 0.5
        self.max_detections = 500
        self.min_box_area = 100  # Área mínima em pixels²
        self.min_box_width = 8
        self.min_box_height = 8
        self.track_history_maxlen = 5  # Mais frames para tracking estável

        self._resetting = False

        # --- Dados de Análise DIRECIONAIS ---
        self.tracks = {}
        self.virtual_lines = []  # linhas virtuais
        self.directional_counts = defaultdict(int)  # Ex: {'Linha1->Linha2': 5}

        self.results_dir = "traffic_results"
        os.makedirs(self.results_dir, exist_ok=True)

        self.build_ui()

        # Atalhos úteis
        self.root.bind("<Control-z>", self.undo_last_line_shortcut)
        self.root.bind("<Control-Return>", lambda e: self.start_analysis())
        self.root.bind("<Escape>", lambda e: self.toggle_drawing_mode(force_off=True))

    # =============================
    #   CONSTRUÇÃO DA UI
    # =============================
    def build_ui(self):
        # Container principal
        main = ctk.CTkFrame(self.root, corner_radius=24, fg_color=STYLE_CONFIG["medium_bg"], border_width=0)
        main.pack(fill="both", expand=True, padx=18, pady=18)
        main.grid_columnconfigure(0, weight=3)
        main.grid_columnconfigure(1, weight=2)
        main.grid_rowconfigure(1, weight=1)

        # --- Cabeçalho ---
        header = ctk.CTkFrame(main, corner_radius=18, fg_color=STYLE_CONFIG["light_bg"], border_width=0)
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=16, pady=(16, 12))
        header.grid_columnconfigure(0, weight=1)

        title = ctk.CTkLabel(
            header,
            text="Análise de Tráfego - Otimizado para Carros Pequenos",
            font=(STYLE_CONFIG["font_family"], 24, "bold"),
            text_color=STYLE_CONFIG["text_color"],
        )
        title.grid(row=0, column=0, sticky="w", padx=16, pady=(16, 6))

        subtitle = ctk.CTkLabel(
            header,
            text="🔍 Detecção aprimorada com confiança 0.15 e resolução Full HD",
            font=(STYLE_CONFIG["font_family"], 12),
            text_color=STYLE_CONFIG["accent_color_secondary"],
        )
        subtitle.grid(row=1, column=0, sticky="w", padx=16, pady=(0, 12))

        controls = ctk.CTkFrame(header, fg_color="transparent")
        controls.grid(row=0, column=1, rowspan=2, sticky="e", padx=16, pady=16)
        controls.grid_columnconfigure((0, 1, 2), weight=0)

        # Botões de ação no cabeçalho
        self.load_btn = make_button(controls, "📤 Carregar Vídeo", self.load_video, STYLE_CONFIG["accent_color_primary"])
        self.load_btn.grid(row=0, column=0, padx=(0, 8))

        self.process_btn = make_button(
            controls,
            "▶️ Começar",
            self.start_analysis,
            STYLE_CONFIG["accent_color_secondary"],
            state="disabled",
        )
        self.process_btn.grid(row=0, column=1, padx=(0, 8))

        self.download_btn = make_button(
            controls,
            "💾 Download",
            self.download_results,
            STYLE_CONFIG["accent_color_tertiary"],
            state="disabled",
        )
        self.download_btn.grid(row=0, column=2)

        # --- Coluna Esquerda: Vídeo + Progresso ---
        left_col = ctk.CTkFrame(main, corner_radius=18, fg_color=STYLE_CONFIG["light_bg"])  # card
        left_col.grid(row=1, column=0, sticky="nsew", padx=(16, 10), pady=(0, 16))
        left_col.grid_rowconfigure(0, weight=1)
        left_col.grid_columnconfigure(0, weight=1)

        # Card de vídeo
        video_card = ctk.CTkFrame(left_col, corner_radius=18, fg_color=STYLE_CONFIG["medium_bg"], border_width=0)
        video_card.grid(row=0, column=0, sticky="nsew", padx=16, pady=16)
        video_card.grid_rowconfigure(0, weight=1)
        video_card.grid_columnconfigure(0, weight=1)

        # Canvas do vídeo (usa tkinter Canvas para performance)
        self.video_canvas = tk.Canvas(
            video_card,
            bg=STYLE_CONFIG["medium_bg"],
            highlightthickness=0,
            bd=0,
            relief="flat",
        )
        self.video_canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas_text = self.video_canvas.create_text(
            400,
            300,
            text="\n\nAguardando vídeo...\n🔍 Detecção otimizada para carros pequenos",
            font=(STYLE_CONFIG["font_family"], 12, "bold"),
            fill="#8A90A6",
        )
        self.video_canvas.bind("<Button-1>", self.on_canvas_click)
        self.video_canvas.bind("<Configure>", self.on_video_resize)

        # Barra inferior de status do vídeo
        status_bar = ctk.CTkFrame(left_col, fg_color=STYLE_CONFIG["medium_bg"], corner_radius=12)
        status_bar.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 16))
        status_bar.grid_columnconfigure(0, weight=1)

        self.file_label = ctk.CTkLabel(status_bar, text="Nenhum arquivo selecionado", text_color=STYLE_CONFIG["muted_text"],
                                       font=(STYLE_CONFIG["font_family"], 11))
        self.file_label.grid(row=0, column=0, sticky="w", padx=16, pady=(10, 4))

        self.progress_bar = ctk.CTkProgressBar(status_bar, height=12, corner_radius=8)
        self.progress_bar.grid(row=1, column=0, sticky="ew", padx=16)
        self.progress_bar.set(0)

        self.progress_var = tk.StringVar(value="Selecione um vídeo para começar.")
        self.progress_label = ctk.CTkLabel(status_bar, textvariable=self.progress_var, text_color=STYLE_CONFIG["muted_text"],
                                            font=(STYLE_CONFIG["font_family"], 11))
        self.progress_label.grid(row=2, column=0, sticky="w", padx=16, pady=(6, 12))

        # --- Coluna Direita: Editor + Resultados ---
        right_col = ctk.CTkFrame(main, corner_radius=18, fg_color=STYLE_CONFIG["light_bg"])  # card
        right_col.grid(row=1, column=1, sticky="nsew", padx=(10, 16), pady=(0, 16))
        right_col.grid_rowconfigure(1, weight=1)
        right_col.grid_columnconfigure(0, weight=1)

        editor = ctk.CTkFrame(right_col, corner_radius=16, fg_color=STYLE_CONFIG["medium_bg"])  # card
        editor.grid(row=0, column=0, sticky="ew", padx=16, pady=(16, 10))
        editor.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(editor, text="Editor de Linhas Virtuais", font=(STYLE_CONFIG["font_family"], 16, "bold"),
                     text_color=STYLE_CONFIG["text_color"]).grid(row=0, column=0, columnspan=3, sticky="w", padx=16, pady=(14, 8))

        info_label = ctk.CTkLabel(editor, text="ℹ️ Mínimo: 2 linhas | 🔍 Conf: 0.15 | 📐 Res: 1920x1080",
                                  font=(STYLE_CONFIG["font_family"], 11), text_color=STYLE_CONFIG["accent_color_secondary"])
        info_label.grid(row=1, column=0, sticky="w", padx=16, pady=(0, 8))

        # Linha de nome + cor
        name_color_row = ctk.CTkFrame(editor, fg_color="transparent")
        name_color_row.grid(row=2, column=0, sticky="ew", padx=16)
        name_color_row.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(name_color_row, text="Nome:", width=50).grid(row=0, column=0, sticky="w")
        self.line_name_entry = ctk.CTkEntry(name_color_row, placeholder_text="Ex.: Entrada", corner_radius=10)
        self.line_name_entry.grid(row=0, column=1, sticky="ew", padx=(6, 8))

        self.line_color_var = tk.StringVar(value='Aqua')
        colors = ['Aqua', 'Red', 'Lime', 'Yellow', 'Fuchsia', 'Orange', 'White']
        self.color_combo = ctk.CTkComboBox(name_color_row, values=colors, variable=self.line_color_var, corner_radius=10,
                                           width=110)
        self.color_combo.grid(row=0, column=2, sticky="e")

        # Botões de linha
        line_btn_row = ctk.CTkFrame(editor, fg_color="transparent")
        line_btn_row.grid(row=3, column=0, sticky="ew", padx=16, pady=(10, 8))
        line_btn_row.grid_columnconfigure((0, 1, 2), weight=1)

        self.add_line_btn = make_button(line_btn_row, "➕ Adicionar Linha", self.toggle_drawing_mode,
                                        STYLE_CONFIG["accent_color_primary"], width=160)
        self.add_line_btn.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        self.undo_line_btn = make_button(line_btn_row, "↩️ Desfazer Última", self.undo_last_line,
                                         STYLE_CONFIG["accent_warning"], width=160)
        self.undo_line_btn.grid(row=0, column=1, sticky="ew", padx=(6, 6))

        self.delete_line_btn = make_button(line_btn_row, "➖ Excluir Selecionada", self.delete_selected_line,
                                           STYLE_CONFIG["accent_color_tertiary"], width=180)
        self.delete_line_btn.grid(row=0, column=2, sticky="ew", padx=(6, 0))

        # Lista de linhas
        list_container = ctk.CTkFrame(editor, corner_radius=12, fg_color=STYLE_CONFIG["light_bg"])  # card
        list_container.grid(row=4, column=0, sticky="ew", padx=16, pady=(6, 14))
        list_container.grid_columnconfigure(0, weight=1)

        self.lines_listbox = tk.Listbox(
            list_container,
            bg=STYLE_CONFIG["light_bg"],
            fg=STYLE_CONFIG["text_color"],
            height=6,
            relief="flat",
            highlightthickness=0,
            selectbackground=STYLE_CONFIG["hover_bg"],
            bd=0,
            activestyle='dotbox'
        )
        self.lines_listbox.grid(row=0, column=0, sticky="ew", padx=10, pady=10)

        # Resultados
        results_card = ctk.CTkFrame(right_col, corner_radius=16, fg_color=STYLE_CONFIG["medium_bg"])  # card
        results_card.grid(row=1, column=0, sticky="nsew", padx=16, pady=(0, 16))
        results_card.grid_rowconfigure(1, weight=1)
        results_card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(results_card, text="Resultados da Análise Direcional", font=(STYLE_CONFIG["font_family"], 16, "bold"),
                     text_color=STYLE_CONFIG["text_color"]).grid(row=0, column=0, sticky="w", padx=16, pady=(14, 8))

        self.results_text = ctk.CTkTextbox(results_card, corner_radius=12, width=200, height=220)
        self.results_text.grid(row=1, column=0, sticky="nsew", padx=16, pady=(0, 16))

        # Rodapé sutil com dica
        footer = ctk.CTkFrame(main, corner_radius=12, fg_color=STYLE_CONFIG["light_bg"])  # card
        footer.grid(row=2, column=0, columnspan=2, sticky="ew", padx=16, pady=(0, 8))
        tip = ctk.CTkLabel(footer, text="🔍 Otimizado para carros pequenos | Ctrl+Enter para iniciar | Esc para sair do desenho",
                           text_color=STYLE_CONFIG["muted_text"], font=(STYLE_CONFIG["font_family"], 11))
        tip.pack(padx=14, pady=10, anchor="w")

        # --------- Referências dos cards e estado inicial da coluna direita ---------
        self.editor_card = editor
        self.results_card = results_card
        # Esconde os resultados até o usuário iniciar a análise
        self.results_card.grid_remove()
    # ===== Helpers de alternância Editor/Resultados =====
    def show_editor_view(self):
        try:
            self.results_card.grid_remove()
        except Exception:
            pass
        self.editor_card.grid()
        if not self.processing:
            self.progress_var.set("Defina pelo menos 2 linhas e clique em 'Começar'.")

    def show_results_view(self):
        try:
            self.editor_card.grid_remove()
        except Exception:
            pass
        self.results_card.grid()

    # =============================
    #   LÓGICA / CALLBACKS
    # =============================
    def on_video_resize(self, event=None):
        if self.current_preview_frame is not None:
            self.show_frame_on_canvas(self.current_preview_frame)

    def show_frame_on_canvas(self, frame):
        canvas_w = self.video_canvas.winfo_width()
        canvas_h = self.video_canvas.winfo_height()
        if canvas_w < 2 or canvas_h < 2:
            return

        frame_h, frame_w, _ = frame.shape
        aspect_ratio = frame_w / frame_h
        if canvas_w / aspect_ratio <= canvas_h:
            new_w, new_h = canvas_w, int(canvas_w / aspect_ratio)
        else:
            new_w, new_h = int(canvas_h * aspect_ratio), canvas_h

        resized_frame = cv2.resize(frame, (new_w, new_h))
        img = Image.fromarray(cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB))
        self.photo = ImageTk.PhotoImage(image=img)

        self.video_canvas.delete("all")
        self.video_canvas.create_image(canvas_w // 2, canvas_h // 2, anchor=tk.CENTER, image=self.photo)
        self.redraw_lines_on_canvas()

    def on_canvas_click(self, event):
        if not self.is_drawing:
            return

        canvas_w, canvas_h = self.video_canvas.winfo_width(), self.video_canvas.winfo_height()
        if not hasattr(self, 'photo'):
            return
        img_w, img_h = self.photo.width(), self.photo.height()
        offset_x, offset_y = (canvas_w - img_w) / 2, (canvas_h - img_h) / 2

        if not (offset_x <= event.x < offset_x + img_w and offset_y <= event.y < offset_y + img_h):
            return

        click_x_img, click_y_img = event.x - offset_x, event.y - offset_y
        proc_w, proc_h = self.processing_resolution
        proc_x, proc_y = int((click_x_img / img_w) * proc_w), int((click_y_img / img_h) * proc_h)

        if self.line_start_point is None:
            self.line_start_point = (proc_x, proc_y)
            self.progress_var.set("Ponto inicial definido. Clique novamente para o ponto final.")
        else:
            line_end_point = (proc_x, proc_y)
            line_name = self.line_name_entry.get() or f"Linha_{len(self.virtual_lines)+1}"
            self.virtual_lines.append({
                "name": line_name,
                "color": self.line_color_var.get(),
                "points": (self.line_start_point, line_end_point),
                "index": len(self.virtual_lines)  # Para identificação única
            })
            self.lines_listbox.insert(tk.END, f"{line_name} ({self.line_color_var.get()})")
            self.toggle_drawing_mode(force_off=True)
            self.redraw_lines_on_canvas()
            self.update_start_button_state()

    def redraw_lines_on_canvas(self):
        canvas_w, canvas_h = self.video_canvas.winfo_width(), self.video_canvas.winfo_height()
        if canvas_w < 2 or canvas_h < 2 or not hasattr(self, 'photo'):
            return

        img_w, img_h = self.photo.width(), self.photo.height()
        offset_x, offset_y = (canvas_w - img_w) / 2, (canvas_h - img_h) / 2
        proc_w, proc_h = self.processing_resolution
        scale_x, scale_y = img_w / proc_w, img_h / proc_h

        # limpa todos os desenhos anteriores de linhas/labels
        self.video_canvas.delete("vline")

        for line in self.virtual_lines:
            p1, p2 = line["points"]
            x1, y1 = int(p1[0] * scale_x + offset_x), int(p1[1] * scale_y + offset_y)
            x2, y2 = int(p2[0] * scale_x + offset_x), int(p2[1] * scale_y + offset_y)
            self.video_canvas.create_line(x1, y1, x2, y2, fill=line["color"], width=3, tags=("vline",))
            self.video_canvas.create_text((x1+x2)//2, (y1+y2)//2 - 10,
                                          text=line["name"], fill=line["color"],
                                          font=(STYLE_CONFIG["font_family"], 10, "bold"),
                                          tags=("vline",))

    def toggle_drawing_mode(self, force_off=False):
        self.is_drawing = (not self.is_drawing) if not force_off else False
        if self.is_drawing:
            self.root.configure(cursor="crosshair")
            self.add_line_btn.configure(text="✖️ Cancelar Desenho")
            self.progress_var.set("Modo de desenho ATIVADO. Clique para definir o ponto inicial.")
        else:
            self.root.configure(cursor="")
            self.add_line_btn.configure(text="➕ Adicionar Linha")
            if not self.processing:
                self.progress_var.set("Modo de desenho desativado.")
            self.line_start_point = None

    def undo_last_line(self):
        if not self.virtual_lines:
            return
        # remove última linha da lista e da listbox
        self.virtual_lines.pop()
        if self.lines_listbox.size() > 0:
            self.lines_listbox.delete(tk.END)
        self.redraw_lines_on_canvas()
        self.update_start_button_state()

    def undo_last_line_shortcut(self, event=None):
        self.undo_last_line()

    def delete_selected_line(self):
        selection = self.lines_listbox.curselection()
        if not selection:
            return

        # Verifica se tentativa de excluir deixaria menos de 2 linhas durante processamento
        if self.processing and len(self.virtual_lines) - len(selection) < 2:
            messagebox.showwarning("Aviso", "Não é possível excluir linhas durante o processamento deixando menos de 2 linhas.")
            return

        for index in sorted(selection, reverse=True):
            del self.virtual_lines[index]
            self.lines_listbox.delete(index)

        # Reindexar as linhas restantes (opcional)
        for i, line in enumerate(self.virtual_lines):
            line["index"] = i

        # redesenha canvas sem as linhas excluídas
        self.redraw_lines_on_canvas()
        self.update_start_button_state()

    def load_video(self):
        filename = filedialog.askopenfilename(title="Selecionar vídeo", filetypes=[("Vídeos", "*.mp4 *.avi *.mov")])
        if filename:
            self.video_path = filename
            self.file_label.configure(text=os.path.basename(filename))
            self.progress_var.set("Vídeo pronto! Adicione pelo menos 2 linhas e clique em 'Começar'.")
            cap = cv2.VideoCapture(self.video_path)
            ret, frame = cap.read()
            if ret:
                self.current_preview_frame = frame
                self.show_frame_on_canvas(frame)
            cap.release()

            # Esconde botão de carregar após vídeo selecionado (visível somente quando necessário)
            self.load_btn.grid_remove()
            self.update_start_button_state()

    def update_start_button_state(self):
        can_start = (self.video_path is not None) and (len(self.virtual_lines) >= 2) and (not self.processing)
        self.process_btn.configure(state="normal" if can_start else "disabled")

    def start_analysis(self):
        if len(self.virtual_lines) < 2:
            messagebox.showwarning("Aviso", "Por favor, adicione pelo menos 2 linhas virtuais antes de iniciar a análise direcional.")
            return
        if not self.video_path:
            messagebox.showwarning("Aviso", "Por favor, carregue um vídeo antes de começar.")
            return

        self.processing = True

        # Botão vira "Parar/Resetar" e FICA CLICÁVEL durante o processamento
        self.process_btn.configure(text="⏹️ Parar/Resetar", command=self.reset_system, state="normal")
        # Download permanece desabilitado até o fim
        self.download_btn.configure(state="disabled")

        # Reset dos dados direcionais
        self.directional_counts.clear()

        # Alterna para tela de resultados
        self.show_results_view()

        self.results_text.delete("1.0", "end")
        self.results_text.insert("end", "🚀 Iniciando análise direcional otimizada para carros pequenos...\n")
        self.results_text.insert("end", f"🔍 Confidence threshold: {self.confidence_threshold} (alta sensibilidade)\n")
        self.results_text.insert("end", f"📐 Resolução de processamento: {self.processing_resolution[0]}x{self.processing_resolution[1]}\n")
        self.results_text.insert("end", f"📊 Configuradas {len(self.virtual_lines)} linhas para análise\n")

        # Carrega modelo se necessário em thread e inicia o processamento
        self.processing_thread = threading.Thread(target=self.process_video_thread, daemon=True)
        self.processing_thread.start()

    def process_video_thread(self):
        try:
            if self.model is None:
                self.root.after(0, lambda: self.progress_var.set("Carregando modelo YOLO otimizado..."))
                # 🚀 USAR MODELO MAIS PRECISO
                try:
                    self.model = YOLO('yolov8s.pt')  # Small - mais preciso que nano
                    self.root.after(0, lambda: self.results_text.insert("end", "✅ Modelo YOLOv8-Small carregado (otimizado para objetos pequenos)\n"))
                except:
                    # Fallback para nano se small não estiver disponível
                    self.model = YOLO('yolov8n.pt')
                    self.root.after(0, lambda: self.results_text.insert("end", "✅ Modelo YOLOv8-Nano carregado\n"))

            self.tracks = {}
            self.process_video()
            self.root.after(0, self.analysis_complete)
        except Exception as e:
            import traceback
            traceback.print_exc()
            # FIX 2: Bind the exception variable `e` to the lambda
            self.root.after(0, lambda e=e: self.analysis_error(str(e)))
            
    def process_video(self):
        cap = cv2.VideoCapture(self.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_count = 0
        proc_w, proc_h = self.processing_resolution

        # 🚀 PARÂMETROS OTIMIZADOS PARA CARROS PEQUENOS
        detection_params = {
            'persist': True,
            'classes': self.detection_classes,  # [0, 1, 2, 3, 5, 7, 14] - expandido
            'verbose': False,
            'conf': self.confidence_threshold,  # 0.15 - muito mais sensível
            'iou': self.iou_threshold,  # 0.5
            'max_det': self.max_detections,  # 500
            'agnostic_nms': True,  # NMS classe-agnóstico
            'half': False,  # Precisão total (não usar FP16)
            'device': None  # Auto-detect GPU/CPU
        }

        self.root.after(0, lambda: self.results_text.insert("end",
            f"🎯 Parâmetros otimizados: conf={self.confidence_threshold}, max_det={self.max_detections}\n"))

        while self.processing:
            ret, frame = cap.read()
            if not ret:
                break

            # Redimensionar para resolução de processamento MAIOR
            frame_resized = cv2.resize(frame, (proc_w, proc_h))

            # 🚀 DETECÇÃO COM PARÂMETROS OTIMIZADOS
            results = self.model.track(frame_resized, **detection_params)

            # Aplicar filtros de tamanho mínimo APÓS detecção
            # FIX 1.1: Pass frame_count as an argument
            frame_with_detections = self.draw_detections_filtered(frame_resized.copy(), results, frame_count)

            if frame_count % 3 == 0:
                self.current_preview_frame = cv2.resize(frame_with_detections, (frame.shape[1], frame.shape[0]))
                self.root.after(0, lambda f=self.current_preview_frame: self.show_frame_on_canvas(f))

            self.analyze_directional_crossings(results)

            frame_count += 1
            if fps > 0 and frame_count % int(max(1, fps)) == 0:
                progress = (frame_count / max(1, total_frames))
                self.root.after(0, lambda p=progress: self.update_progress(p))

        cap.release()

    # FIX 1.2: Accept frame_count as an argument
    def draw_detections_filtered(self, frame, results, frame_count):
        """🚀 Desenho com filtros otimizados para objetos pequenos"""
        if results[0].boxes is None or results[0].boxes.id is None:
            return frame

        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        track_ids = results[0].boxes.id.cpu().numpy().astype(int)
        confidences = results[0].boxes.conf.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy().astype(int) if results[0].boxes.cls is not None else None

        # Contador de detecções antes e depois do filtro
        total_detections = len(boxes)
        valid_detections = 0

        for i, (box, track_id, conf) in enumerate(zip(boxes, track_ids, confidences)):
            x1, y1, x2, y2 = box
            width, height = x2 - x1, y2 - y1
            area = width * height

            # 🚀 FILTROS MAIS PERMISSIVOS PARA OBJETOS PEQUENOS
            if (area >= self.min_box_area and
                width >= self.min_box_width and
                height >= self.min_box_height):

                valid_detections += 1

                # Cor baseada na classe se disponível
                if classes is not None:
                    class_id = classes[i]
                    # Cores diferentes para diferentes tipos
                    color_map = {
                        0: (255, 255, 0),    # person - amarelo
                        1: (0, 255, 255),    # bicycle - ciano
                        2: (0, 255, 0),      # car - verde
                        3: (255, 0, 255),    # motorcycle - magenta
                        5: (0, 0, 255),      # bus - vermelho
                        7: (255, 165, 0),    # truck - laranja
                        14: (255, 255, 255)  # bird - branco
                    }
                    color = color_map.get(class_id, (0, 255, 160))
                    class_names = {0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle',
                                   5: 'bus', 7: 'truck', 14: 'bird'}
                    class_name = class_names.get(class_id, 'obj')
                else:
                    color = (0, 255, 160)
                    class_name = 'obj'

                # Desenhar detecção
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                # Label com mais informações
                label = f"ID:{track_id} {class_name} {conf:.2f} {width}x{height}"
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                cv2.rectangle(frame, (x1, y1 - h - 8), (x1 + w, y1), color, -1)
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)

        # Atualizar estatísticas em tempo real (sem flood)
        if frame_count % 30 == 0:  # A cada 30 frames
            stats_msg = f"🔍 Frame {frame_count}: {valid_detections}/{total_detections} detecções válidas\n"
            self.root.after(0, lambda msg=stats_msg: self.results_text.insert("end", msg))

        return frame

    def draw_detections(self, frame, results):
        # Método legado mantido para compatibilidade
        return self.draw_detections_filtered(frame, results)

    def analyze_directional_crossings(self, results):
        """🚀 Análise com filtros de tamanho otimizados"""
        if results[0].boxes is None or results[0].boxes.id is None:
            return

        boxes = results[0].boxes.xywh.cpu().numpy()
        track_ids = results[0].boxes.id.cpu().numpy().astype(int)
        confidences = results[0].boxes.conf.cpu().numpy()

        for box, track_id, conf in zip(boxes, track_ids, confidences):
            x, y, w, h = box

            # 🚀 FILTRO DE TAMANHO MÍNIMO ANTES DO TRACKING
            area = w * h
            if (area < self.min_box_area or
                w < self.min_box_width or
                h < self.min_box_height):
                continue  # Ignorar objetos muito pequenos

            center_point = (int(x), int(y))

            if track_id not in self.tracks:
                self.tracks[track_id] = {
                    'history': deque(maxlen=self.track_history_maxlen),  # 5 frames para mais estabilidade
                    'line_crossings': [],
                    'last_crossing_frame': -1,
                    'confidence_history': deque(maxlen=5),  # Histórico de confiança
                    'size_history': deque(maxlen=5)  # Histórico de tamanho
                }

            # Armazenar históricos para análise de estabilidade
            self.tracks[track_id]['history'].append(center_point)
            self.tracks[track_id]['confidence_history'].append(conf)
            self.tracks[track_id]['size_history'].append(area)

            if len(self.tracks[track_id]['history']) >= 2:
                prev_point = self.tracks[track_id]['history'][-2]
                curr_point = self.tracks[track_id]['history'][-1]

                # 🚀 VERIFICAÇÃO DE ESTABILIDADE DO TRACK
                avg_conf = sum(self.tracks[track_id]['confidence_history']) / len(self.tracks[track_id]['confidence_history'])
                if avg_conf < 0.1:  # Track muito instável
                    continue

                # Verifica cruzamento com cada linha
                for line in self.virtual_lines:
                    line_name = line['name']

                    if self.line_segments_intersect(prev_point, curr_point, line['points'][0], line['points'][1]):
                        # Evita duplicações imediatas
                        if (len(self.tracks[track_id]['line_crossings']) == 0 or
                           self.tracks[track_id]['line_crossings'][-1] != line_name):

                            self.tracks[track_id]['line_crossings'].append(line_name)

                            # Se este é o segundo cruzamento ou mais, registra a direção
                            if len(self.tracks[track_id]['line_crossings']) >= 2:
                                last_two = self.tracks[track_id]['line_crossings'][-2:]
                                direction = f"{last_two[0]}->{last_two[1]}"
                                self.directional_counts[direction] += 1

                                # Log detalhado do cruzamento
                                crossing_info = f"✅ ID:{track_id} {direction} (conf:{avg_conf:.2f}, area:{area:.0f})\n"
                                self.root.after(0, lambda info=crossing_info: self.results_text.insert("end", info))

                                self.root.after(0, self.update_live_results)

    def update_live_results(self):
        # Manter apenas os resultados atualizados no final
        current_text = self.results_text.get("1.0", "end")
        lines = current_text.split("\n")

        # Manter apenas as primeiras linhas (info inicial) e estatísticas
        header_lines = [line for line in lines[:6] if line.strip()]  # Info inicial

        # Adicionar contadores atualizados
        result_lines = ["\n📊 CONTAGEM DIRECIONAL EM TEMPO REAL:", "="*40]

        if not self.directional_counts:
            result_lines.append("Aguardando cruzamentos direcionais...")
        else:
            total_movements = 0
            for direction, count in sorted(self.directional_counts.items()):
                result_lines.append(f"🔄 {direction}: {count} veículos")
                total_movements += count

            result_lines.append(f"\n📈 Total de movimentos direcionais: {total_movements}")

        # Atualizar texto completo
        self.results_text.delete("1.0", "end")
        all_content = "\n".join(header_lines + result_lines)
        self.results_text.insert("end", all_content)
        
    def analysis_complete(self):
        if self._resetting:
            return  # durante reset, ignorar
        # Só considerar análise completa se não estiver em modo de parada manual
        if not self.processing:
            # Foi interrompido manualmente
            self.progress_var.set("⏹️ Processamento interrompido.")
        else:
            self.progress_var.set("✅ Análise direcional concluída!")
        self.processing = False
        self.progress_bar.set(1 if self.directional_counts else self.progress_bar._value)

        # Download disponível somente após conclusão real (não interrupção)
        if self.directional_counts:
            self.download_btn.configure(state="normal")

        # Botão de ação volta ao estado inicial (habilitado para novo ciclo)
        self.process_btn.configure(text="▶️ Começar", command=self.start_analysis, state="disabled")
        # Exibe novamente o botão de carregar (se o usuário quiser trocar o vídeo)
        if self.video_path is None:
            self.load_btn.grid()
        self.update_start_button_state()

        self.generate_directional_report()
        # Mensagem amigável (somente se houve processamento até o fim)
        if self.directional_counts:
            try:
                messagebox.showinfo("Sucesso", "Análise direcional concluída!")
            except:
                pass

    def update_progress(self, progress):
        # progress em [0,1]
        self.progress_bar.set(max(0.0, min(1.0, float(progress))))
        self.progress_var.set(f"Processando: {progress*100:.1f}%")

    def analysis_error(self, error_msg):
        if self._resetting:
            return
        self.processing = False
        self.progress_var.set(f"❌ Erro na análise")
        # permite reiniciar após erro
        self.process_btn.configure(text="🔁 Reiniciar", command=self.reset_system, state="normal")
        try:
            messagebox.showerror("Erro de Análise", f"Ocorreu um erro: {error_msg}")
        except:
            pass

    def reset_system(self):
        # permite parar durante processamento
        self._resetting = True
        try:
            # interrompe processamento
            self.processing = False

            # aguarda thread encerrar gentilmente (se existir)
            th = self.processing_thread
            self.processing_thread = None
            if th and th.is_alive():
                # não bloquear GUI: apenas sinalizamos e deixamos terminar
                pass

            # limpa estado
            self.model = None  # se quiser reaproveitar, comente esta linha
            self.video_path = None
            self.tracks.clear()
            self.virtual_lines.clear()
            self.directional_counts.clear()
            self.line_start_point = None
            self.current_preview_frame = None

            # limpa UI
            self.lines_listbox.delete(0, tk.END)
            self.results_text.delete("1.0", "end")
            self.results_text.insert("end", "🧼 Sistema reiniciado. Carregue um novo vídeo e adicione linhas.\n")
            self.file_label.configure(text="Nenhum arquivo selecionado")
            self.progress_bar.set(0)
            self.progress_var.set("Selecione um vídeo para começar.")

            # limpa canvas e volta mensagem
            self.video_canvas.delete("all")
            self.canvas_text = self.video_canvas.create_text(
                self.video_canvas.winfo_width()//2 or 400,
                self.video_canvas.winfo_height()//2 or 300,
                text="\n\nAguardando vídeo...\n🔍 Detecção otimizada para carros pequenos",
                font=(STYLE_CONFIG["font_family"], 12, "bold"),
                fill="#8A90A6",
            )

            # botões
            self.load_btn.grid()
            self.download_btn.configure(state="disabled")
            self.add_line_btn.configure(text="➕ Adicionar Linha")
            self.is_drawing = False

            # volta "Começar"
            self.process_btn.configure(text="▶️ Começar", command=self.start_analysis, state="disabled")

            # Volta a tela de edição
            self.show_editor_view()
        finally:
            self._resetting = False

    def generate_directional_report(self):
        self.results_text.delete("1.0", "end")

        report = "🚦 RELATÓRIO FINAL - ANÁLISE OTIMIZADA PARA CARROS PEQUENOS\n" + "="*60 + "\n\n"

        if not self.directional_counts:
            report += "❌ Nenhum movimento direcional detectado.\n"
            report += "🔍 Dicas para melhorar a detecção:\n"
            report += "• Verifique se as linhas estão bem posicionadas\n"
            report += "• Confirme que veículos cruzam as linhas na sequência esperada\n"
            report += f"• Parâmetros atuais: conf={self.confidence_threshold}, res={self.processing_resolution[0]}x{self.processing_resolution[1]}\n"
        else:
            # Estatísticas gerais
            total_movements = sum(self.directional_counts.values())
            unique_directions = len(self.directional_counts)

            report += f"📊 RESUMO GERAL (Detecção Otimizada):\n"
            report += f"• Total de movimentos direcionais: {total_movements}\n"
            report += f"• Direções únicas detectadas: {unique_directions}\n"
            report += f"• Linhas configuradas: {len(self.virtual_lines)}\n"
            report += f"• Confidence threshold usado: {self.confidence_threshold} (alta sensibilidade)\n"
            report += f"• Resolução de processamento: {self.processing_resolution[0]}x{self.processing_resolution[1]}\n"
            report += f"• Classes detectadas: {len(self.detection_classes)} tipos\n\n"

            report += "🔄 CONTAGEM POR DIREÇÃO:\n"
            report += "-" * 35 + "\n"

            # Organiza por contagem (maior para menor)
            sorted_directions = sorted(self.directional_counts.items(), key=lambda x: x[1], reverse=True)

            for direction, count in sorted_directions:
                percentage = (count / total_movements) * 100 if total_movements > 0 else 0
                report += f"📍 {direction:<25}: {count:>3} veículos ({percentage:.1f}%)\n"

            # Análise por linha (quantos saíram/entraram)
            report += f"\n📈 ANÁLISE POR LINHA:\n"
            report += "-" * 25 + "\n"

            line_stats = defaultdict(lambda: {'saidas': 0, 'entradas': 0})

            for direction, count in self.directional_counts.items():
                origem, destino = direction.split('->')
                line_stats[origem]['saidas'] += count
                line_stats[destino]['entradas'] += count

            for line in self.virtual_lines:
                line_name = line['name']
                if line_name in line_stats:
                    saidas = line_stats[line_name]['saidas']
                    entradas = line_stats[line_name]['entradas']
                    saldo = entradas - saidas
                    saldo_text = f"(+{saldo})" if saldo > 0 else f"({saldo})" if saldo < 0 else "(=)"
                    report += f"• {line_name}:\n"
                    report += f"  └─ Saídas: {saidas} | Entradas: {entradas} | Saldo: {saldo_text}\n"
                else:
                    report += f"• {line_name}: Sem movimentos detectados\n"

            report += f"\n🚀 OTIMIZAÇÕES APLICADAS:\n"
            report += f"• Confidence threshold reduzido: {self.confidence_threshold} (vs. 0.4 padrão)\n"
            report += f"• Resolução Full HD: {self.processing_resolution[0]}x{self.processing_resolution[1]}\n"
            report += f"• Classes expandidas: {len(self.detection_classes)} tipos de veículos\n"
            report += f"• Filtros de tamanho permissivos: área ≥{self.min_box_area}px²\n"
            report += f"• Tracking estabilizado: {self.track_history_maxlen} frames de histórico\n"

        self.results_text.insert("end", report)
        self.save_directional_csv_report()

    def save_directional_csv_report(self):
        if not self.directional_counts:
            return

        # CSV com dados direcionais
        directional_data = []
        for direction, count in self.directional_counts.items():
            origem, destino = direction.split('->')
            directional_data.append({
                'Origem': origem,
                'Destino': destino,
                'Direção': direction,
                'Contagem': count,
                'Confidence_Threshold': self.confidence_threshold,
                'Resolução': f"{self.processing_resolution[0]}x{self.processing_resolution[1]}",
                'Classes_Detectadas': len(self.detection_classes)
            })

        df_directional = pd.DataFrame(directional_data)
        df_directional.to_csv(os.path.join(self.results_dir, 'directional_report_optimized.csv'), index=False)

        # CSV com estatísticas por linha
        line_stats = defaultdict(lambda: {'saidas': 0, 'entradas': 0})

        for direction, count in self.directional_counts.items():
            origem, destino = direction.split('->')
            line_stats[origem]['saidas'] += count
            line_stats[destino]['entradas'] += count

        line_data = []
        for line in self.virtual_lines:
            line_name = line['name']
            saidas = line_stats[line_name]['saidas'] if line_name in line_stats else 0
            entradas = line_stats[line_name]['entradas'] if line_name in line_stats else 0
            saldo = entradas - saidas

            line_data.append({
                'Linha': line_name,
                'Saidas': saidas,
                'Entradas': entradas,
                'Saldo': saldo,
                'Cor': line['color'],
                'Otimizado_Para': 'Carros_Pequenos'
            })

        df_lines = pd.DataFrame(line_data)
        df_lines.to_csv(os.path.join(self.results_dir, 'line_statistics_optimized.csv'), index=False)

    def download_results(self):
        destination = filedialog.askdirectory(title="Selecionar pasta para salvar resultados")
        if not destination:
            return
        try:
            files_copied = 0

            # Copia relatório direcional otimizado
            directional_file = os.path.join(self.results_dir, 'directional_report_optimized.csv')
            if os.path.exists(directional_file):
                shutil.copy2(directional_file, destination)
                files_copied += 1

            # Copia estatísticas por linha otimizadas
            stats_file = os.path.join(self.results_dir, 'line_statistics_optimized.csv')
            if os.path.exists(stats_file):
                shutil.copy2(stats_file, destination)
                files_copied += 1

            if files_copied > 0:
                try:
                    messagebox.showinfo("Sucesso",
                                      f"{files_copied} arquivo(s) salvos com sucesso em:\n{destination}\n\n" +
                                      "Arquivos (Otimizados):\n• directional_report_optimized.csv\n• line_statistics_optimized.csv\n\n" +
                                      "🚀 Detecção otimizada para carros pequenos aplicada!")
                except:
                    pass
            else:
                try:
                    messagebox.showwarning("Aviso", "Nenhum arquivo de relatório para salvar.")
                except:
                    pass
        except Exception as e:
            try:
                messagebox.showerror("Erro", f"Erro ao salvar arquivo: {str(e)}")
            except:
                pass

    # =============================
    #   GEOMETRIA / INTERSEÇÃO (sem alterações)
    # =============================
    def on_segment(self, p, q, r):
        return (q[0] <= max(p[0], r[0]) and q[0] >= min(p[0], r[0]) and q[1] <= max(p[1], r[1]) and q[1] >= min(p[1], r[1]))

    def orientation(self, p, q, r):
        val = (q[1] - p[1]) * (r[0] - q[0]) - (q[0] - p[0]) * (r[1] - q[1])
        if val == 0:
            return 0
        return 1 if val > 0 else 2

    def line_segments_intersect(self, p1, q1, p2, q2):
        o1, o2, o3, o4 = self.orientation(p1, q1, p2), self.orientation(p1, q1, q2), self.orientation(p2, q2, p1), self.orientation(p2, q2, q1)
        if o1 != o2 and o3 != o4:
            return True
        if o1 == 0 and self.on_segment(p1, p2, q1):
            return True
        if o2 == 0 and self.on_segment(p1, q2, q1):
            return True
        if o3 == 0 and self.on_segment(p2, p1, q2):
            return True
        if o4 == 0 and self.on_segment(p2, q1, q2):
            return True
        return False

# =============================
#   ENTRADA
# =============================

def main():
    root = ctk.CTk()
    # Centraliza janela
    screen_w, screen_h = root.winfo_screenwidth(), root.winfo_screenheight()
    win_w, win_h = 1280, 800
    x, y = (screen_w//2) - (win_w//2), (screen_h//2) - (win_h//2)
    root.geometry(f"{win_w}x{win_h}+{x}+{y}")

    app = TrafficAnalyzerDesktop(root)
    root.mainloop()

if __name__ == "__main__":
    main()