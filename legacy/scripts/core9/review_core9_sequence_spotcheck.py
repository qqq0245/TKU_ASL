from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import tkinter as tk
from PIL import Image, ImageDraw, ImageFont, ImageTk
from tkinter import messagebox


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = PROJECT_ROOT / "reports" / "core9_v1_manual_spotcheck_sheet.csv"
WINDOW_TITLE = "Core9 Sequence 人工 Spot-check 工具"
CANVAS_WIDTH = 960
CANVAS_HEIGHT = 540
FRAME_DELAY_MS = 60
BG_COLOR = "#f5f5f5"
FONT_FAMILY = "Microsoft JhengHei UI"

POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

REVIEW_COLUMNS = [
    "reviewer_check_sign",
    "reviewer_check_temporal_quality",
    "reviewer_check_padding_reasonable",
    "reviewer_check_keep_for_training",
    "reviewer_note",
]


def safe_font(size: int, bold: bool = False):
    weight = "bold" if bold else "normal"
    return (FONT_FAMILY, size, weight)


class SequenceReviewApp:
    def __init__(self, root: tk.Tk, csv_path: Path):
        self.root = root
        self.csv_path = csv_path
        self.rows = self._load_rows(csv_path)
        self.index = self._find_first_incomplete_index()

        self.sequence_tensor: np.ndarray | None = None
        self.temporal_mask: np.ndarray | None = None
        self.frame_indices: np.ndarray | None = None
        self.frame_count_used = 0
        self.current_frame_idx = 0
        self.playing = True
        self.dragging_slider = False

        self.sign_var = tk.StringVar()
        self.temporal_var = tk.StringVar()
        self.padding_var = tk.StringVar()
        self.keep_var = tk.StringVar()
        self.status_var = tk.StringVar()
        self.progress_var = tk.StringVar()
        self.info_var = tk.StringVar()
        self.frame_info_var = tk.StringVar()

        self.root.title(WINDOW_TITLE)
        self.root.geometry("1220x980")
        self.root.configure(bg=BG_COLOR)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self._build_ui()
        self._bind_keys()
        self.load_row(self.index)
        self._update_animation()

    def _load_rows(self, path: Path) -> list[dict[str, str]]:
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            for col in REVIEW_COLUMNS:
                row.setdefault(col, "")
        return rows

    def _find_first_incomplete_index(self) -> int:
        for idx, row in enumerate(self.rows):
            if any(not row.get(col, "").strip() for col in REVIEW_COLUMNS[:-1]):
                return idx
        return 0

    def _save_rows(self):
        fieldnames = list(self.rows[0].keys())
        backup_path = self.csv_path.with_suffix(".backup.csv")
        if not backup_path.exists():
            backup_path.write_text(self.csv_path.read_text(encoding="utf-8"), encoding="utf-8")
        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.rows)

    def _build_ui(self):
        top = tk.Frame(self.root, bg=BG_COLOR)
        top.pack(fill="x", padx=12, pady=(12, 6))

        tk.Label(
            top,
            text="Core9 Sequence 人工 Spot-check",
            font=safe_font(20, True),
            bg=BG_COLOR,
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            top,
            text="空白鍵：儲存並下一筆　左右鍵：切換樣本　P：播放/暫停　R：回到開頭　S：儲存　U：下一個未完成",
            font=safe_font(11),
            bg=BG_COLOR,
            fg="#444444",
            anchor="w",
        ).pack(fill="x", pady=(4, 0))

        self.canvas_label = tk.Label(self.root, bg="white", relief="solid", bd=1)
        self.canvas_label.pack(padx=12, pady=(0, 8))

        slider_frame = tk.Frame(self.root, bg=BG_COLOR)
        slider_frame.pack(fill="x", padx=12, pady=(0, 8))
        self.frame_scale = tk.Scale(
            slider_frame,
            from_=0,
            to=95,
            orient="horizontal",
            resolution=1,
            length=960,
            showvalue=False,
            command=self.on_scale_change,
            bg=BG_COLOR,
            highlightthickness=0,
        )
        self.frame_scale.pack(side="left", fill="x", expand=True)
        tk.Label(
            slider_frame,
            textvariable=self.frame_info_var,
            font=safe_font(10),
            bg=BG_COLOR,
            width=28,
            anchor="w",
        ).pack(side="left", padx=(10, 0))

        bottom = tk.Frame(self.root, bg=BG_COLOR)
        bottom.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        info_box = tk.LabelFrame(bottom, text="樣本資訊", font=safe_font(12, True), bg=BG_COLOR, padx=10, pady=8)
        info_box.pack(fill="x", pady=(0, 10))
        tk.Label(info_box, textvariable=self.progress_var, font=safe_font(12, True), bg=BG_COLOR, anchor="w").pack(fill="x")
        tk.Label(info_box, textvariable=self.info_var, font=("Consolas", 10), bg=BG_COLOR, justify="left", anchor="w").pack(fill="x", pady=(6, 0))

        review_box = tk.LabelFrame(bottom, text="人工判定", font=safe_font(12, True), bg=BG_COLOR, padx=10, pady=10)
        review_box.pack(fill="x", pady=(0, 10))

        self._add_radio_row(review_box, "sign 是否合理", self.sign_var, [("yes", "是"), ("no", "否"), ("uncertain", "不確定")], 0)
        self._add_radio_row(review_box, "temporal 品質", self.temporal_var, [("good", "良好"), ("ok", "可接受"), ("bad", "有問題")], 1)
        self._add_radio_row(review_box, "padding 是否合理", self.padding_var, [("yes", "是"), ("no", "否"), ("uncertain", "不確定")], 2)
        self._add_radio_row(review_box, "保留進訓練", self.keep_var, [("yes", "保留"), ("no", "不保留"), ("uncertain", "待定")], 3)

        note_box = tk.LabelFrame(bottom, text="reviewer_note", font=safe_font(12, True), bg=BG_COLOR, padx=10, pady=8)
        note_box.pack(fill="both", expand=True, pady=(0, 10))
        self.note_text = tk.Text(note_box, height=8, font=safe_font(11))
        self.note_text.pack(fill="both", expand=True)

        action_frame = tk.Frame(bottom, bg=BG_COLOR)
        action_frame.pack(fill="x")
        tk.Button(action_frame, text="上一筆", font=safe_font(11), command=self.prev_row, width=10).pack(side="left")
        tk.Button(action_frame, text="下一筆", font=safe_font(11), command=self.next_row, width=10).pack(side="left", padx=(8, 0))
        tk.Button(action_frame, text="播放/暫停", font=safe_font(11), command=self.toggle_play, width=10).pack(side="left", padx=(8, 0))
        tk.Button(action_frame, text="回到開頭", font=safe_font(11), command=self.restart_sequence, width=10).pack(side="left", padx=(8, 0))
        tk.Button(action_frame, text="下一個未完成", font=safe_font(11), command=self.next_incomplete_row, width=12).pack(side="left", padx=(8, 0))
        tk.Button(action_frame, text="儲存", font=safe_font(11), command=self.save_current_row, width=10).pack(side="left", padx=(8, 0))

        tk.Label(bottom, textvariable=self.status_var, font=safe_font(10), bg=BG_COLOR, fg="#006400", anchor="w").pack(fill="x", pady=(8, 0))

    def _add_radio_row(self, parent, title: str, variable: tk.StringVar, options: list[tuple[str, str]], row: int):
        frame = tk.Frame(parent, bg=BG_COLOR)
        frame.grid(row=row, column=0, sticky="ew", pady=4)
        frame.grid_columnconfigure(0, weight=1)
        tk.Label(frame, text=title, font=safe_font(11), bg=BG_COLOR, anchor="w").grid(row=0, column=0, sticky="w")
        options_frame = tk.Frame(frame, bg=BG_COLOR)
        options_frame.grid(row=1, column=0, sticky="w", pady=(4, 0))
        for value, label in options:
            tk.Radiobutton(
                options_frame,
                text=label,
                variable=variable,
                value=value,
                font=safe_font(11),
                bg=BG_COLOR,
                anchor="w",
            ).pack(side="left", padx=(0, 18))

    def _bind_keys(self):
        self.root.bind("<space>", self.on_space_next)
        self.root.bind("<Left>", lambda event: self.prev_row())
        self.root.bind("<Right>", lambda event: self.next_row())
        self.root.bind("<Key-p>", lambda event: self.toggle_play())
        self.root.bind("<Key-P>", lambda event: self.toggle_play())
        self.root.bind("<Key-r>", lambda event: self.restart_sequence())
        self.root.bind("<Key-R>", lambda event: self.restart_sequence())
        self.root.bind("<Key-s>", lambda event: self.save_current_row())
        self.root.bind("<Key-S>", lambda event: self.save_current_row())
        self.root.bind("<Key-u>", lambda event: self.next_incomplete_row())
        self.root.bind("<Key-U>", lambda event: self.next_incomplete_row())

    def load_row(self, index: int):
        self.index = max(0, min(index, len(self.rows) - 1))
        row = self.rows[self.index]

        self.sign_var.set(row.get("reviewer_check_sign", ""))
        self.temporal_var.set(row.get("reviewer_check_temporal_quality", ""))
        self.padding_var.set(row.get("reviewer_check_padding_reasonable", ""))
        self.keep_var.set(row.get("reviewer_check_keep_for_training", ""))
        self.note_text.delete("1.0", "end")
        self.note_text.insert("1.0", row.get("reviewer_note", ""))

        self._load_sequence_npz(Path(row["sequence_output_path"]))
        self.current_frame_idx = 0
        self.frame_scale.set(0)
        self.playing = True

        info_lines = [
            f"sample_id={row['sample_id']}    gloss={row['gloss']}    split={row['experiment_split']}",
            f"review_flag={row['review_flag']}    short_sequence_flag={row['short_sequence_flag']}",
            f"review_reason={row['review_reason'] or '-'}",
            f"training_prep_note={row['training_prep_note'] or '-'}",
            f"sequence_path={row['sequence_output_path']}",
        ]
        self.info_var.set("\n".join(info_lines))
        self.progress_var.set(f"第 {self.index + 1} / {len(self.rows)} 筆")
        self._render_current_frame()
        self.status_var.set("")

    def _load_sequence_npz(self, path: Path):
        self.sequence_tensor = None
        self.temporal_mask = None
        self.frame_indices = None
        self.frame_count_used = 0
        try:
            data = np.load(path)
            self.sequence_tensor = data["sequence_tensor"]
            self.temporal_mask = data["temporal_mask"]
            self.frame_indices = data["sequence_frame_indices_used"]
            self.frame_count_used = int(self.temporal_mask.sum())
        except Exception as exc:
            self.status_var.set(f"載入 sequence 失敗：{exc}")

    def _sequence_stats_text(self, frame_idx: int) -> str:
        if self.temporal_mask is None or self.frame_indices is None:
            return "sequence 未載入"
        is_valid = bool(self.temporal_mask[frame_idx])
        source_idx = int(self.frame_indices[frame_idx])
        return (
            f"frame {frame_idx + 1}/96    valid={1 if is_valid else 0}    "
            f"source_index={source_idx}    frame_count_used={self.frame_count_used}    padding={96 - self.frame_count_used}"
        )

    def _render_current_frame(self):
        image = self._build_frame_image(self.current_frame_idx)
        photo = ImageTk.PhotoImage(image=image)
        self.canvas_label.configure(image=photo)
        self.canvas_label.image = photo
        self.frame_info_var.set(self._sequence_stats_text(self.current_frame_idx))

    def _build_frame_image(self, frame_idx: int) -> Image.Image:
        image = Image.new("RGB", (CANVAS_WIDTH, CANVAS_HEIGHT), color="white")
        draw = ImageDraw.Draw(image)

        if self.sequence_tensor is None or self.temporal_mask is None or self.frame_indices is None:
            draw.text((40, 40), "sequence 載入失敗", fill="red", font=ImageFont.load_default())
            return image

        frame = self.sequence_tensor[frame_idx]
        is_valid = bool(self.temporal_mask[frame_idx])
        source_idx = int(self.frame_indices[frame_idx])

        # subtle guide area
        draw.rectangle((30, 30, CANVAS_WIDTH - 30, CANVAS_HEIGHT - 30), outline="#dddddd", width=1)
        draw.text((40, 40), f"frame={frame_idx + 1}/96   valid={int(is_valid)}   source_index={source_idx}", fill="#222222", font=ImageFont.load_default())
        draw.text((40, 60), f"used={self.frame_count_used}   padding={96 - self.frame_count_used}", fill="#222222", font=ImageFont.load_default())

        if not is_valid:
            draw.rectangle((80, 120, CANVAS_WIDTH - 80, CANVAS_HEIGHT - 120), outline="#999999", width=2)
            draw.text((CANVAS_WIDTH // 2 - 120, CANVAS_HEIGHT // 2 - 10), "Padding frame", fill="#666666", font=ImageFont.load_default())
            return image

        self._draw_pose(draw, frame[0:33], "#2E8B57")
        self._draw_hand(draw, frame[33:54], "#C0392B")
        self._draw_hand(draw, frame[54:75], "#1F78B4")
        return image

    def _xy(self, point: np.ndarray) -> tuple[float, float]:
        x = float(point[0]) * (CANVAS_WIDTH - 120) + 60
        y = float(point[1]) * (CANVAS_HEIGHT - 120) + 60
        return x, y

    def _draw_pose(self, draw: ImageDraw.ImageDraw, pose: np.ndarray, color: str):
        for a, b in POSE_CONNECTIONS:
            if pose[a][3] > 0 and pose[b][3] > 0:
                draw.line([self._xy(pose[a]), self._xy(pose[b])], fill=color, width=3)
        for point in pose:
            if point[3] > 0:
                x, y = self._xy(point)
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color, outline=color)

    def _draw_hand(self, draw: ImageDraw.ImageDraw, hand: np.ndarray, color: str):
        for a, b in HAND_CONNECTIONS:
            if hand[a][3] > 0 and hand[b][3] > 0:
                draw.line([self._xy(hand[a]), self._xy(hand[b])], fill=color, width=3)
        for point in hand:
            if point[3] > 0:
                x, y = self._xy(point)
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color, outline=color)

    def _update_animation(self):
        if self.playing and self.sequence_tensor is not None and not self.dragging_slider:
            self._render_current_frame()
            if self.frame_count_used > 0:
                end_frame = max(0, self.frame_count_used - 1)
                self.current_frame_idx += 1
                if self.current_frame_idx > end_frame:
                    self.current_frame_idx = 0
                self.frame_scale.set(self.current_frame_idx)
        self.root.after(FRAME_DELAY_MS, self._update_animation)

    def on_scale_change(self, value: str):
        try:
            idx = int(float(value))
        except ValueError:
            return
        self.dragging_slider = True
        self.current_frame_idx = max(0, min(idx, 95))
        self._render_current_frame()
        self.dragging_slider = False

    def save_current_row(self):
        row = self.rows[self.index]
        row["reviewer_check_sign"] = self.sign_var.get()
        row["reviewer_check_temporal_quality"] = self.temporal_var.get()
        row["reviewer_check_padding_reasonable"] = self.padding_var.get()
        row["reviewer_check_keep_for_training"] = self.keep_var.get()
        row["reviewer_note"] = self.note_text.get("1.0", "end").strip()
        self._save_rows()
        self.status_var.set(f"已儲存：第 {self.index + 1} 筆")

    def next_row(self):
        self.save_current_row()
        if self.index >= len(self.rows) - 1:
            self.status_var.set("已經是最後一筆")
            return
        self.load_row(self.index + 1)

    def prev_row(self):
        self.save_current_row()
        if self.index <= 0:
            self.status_var.set("已經是第一筆")
            return
        self.load_row(self.index - 1)

    def next_incomplete_row(self):
        self.save_current_row()
        for idx in range(self.index + 1, len(self.rows)):
            row = self.rows[idx]
            if any(not row.get(col, "").strip() for col in REVIEW_COLUMNS[:-1]):
                self.load_row(idx)
                return
        self.status_var.set("後面沒有未完成樣本")

    def toggle_play(self):
        self.playing = not self.playing
        self.status_var.set("播放中" if self.playing else "已暫停")

    def restart_sequence(self):
        self.current_frame_idx = 0
        self.frame_scale.set(0)
        self.playing = True
        self.status_var.set("已回到開頭")

    def on_space_next(self, event):
        self.next_row()
        return "break"

    def on_close(self):
        try:
            self.save_current_row()
        except Exception as exc:
            if not messagebox.askyesno("關閉確認", f"儲存時發生問題：{exc}\n仍要關閉嗎？"):
                return
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="Core9 v1 sequence manual spot-check tool")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="spot-check sheet CSV path")
    args = parser.parse_args()

    if not args.csv.exists():
        raise FileNotFoundError(f"找不到 CSV：{args.csv}")

    root = tk.Tk()
    SequenceReviewApp(root, args.csv)
    root.mainloop()


if __name__ == "__main__":
    main()
