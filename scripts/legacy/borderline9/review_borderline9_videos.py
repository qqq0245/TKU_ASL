import argparse
import csv
from pathlib import Path

import cv2
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import messagebox


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CSV = PROJECT_ROOT / "reports" / "legacy" / "borderline9" / "borderline_9_manual_review_sheet.csv"
WINDOW_TITLE = "手語影片人工抽查工具"
VIDEO_WIDTH = 960
VIDEO_HEIGHT = 540
FRAME_DELAY_MS = 33


class ReviewApp:
    def __init__(self, root: tk.Tk, csv_path: Path):
        self.root = root
        self.csv_path = csv_path
        self.rows = self._load_rows(csv_path)
        self.index = 0
        self.cap = None
        self.current_frame = None
        self.playing = True

        self.sign_correct_var = tk.StringVar()
        self.framing_ok_var = tk.StringVar()
        self.motion_complete_var = tk.StringVar()
        self.quality_ok_var = tk.StringVar()
        self.confusion_risk_var = tk.StringVar()
        self.status_var = tk.StringVar()
        self.info_var = tk.StringVar()
        self.progress_var = tk.StringVar()
        self.video_state_var = tk.StringVar()

        self.root.title(WINDOW_TITLE)
        self.root.geometry("1180x980")
        self.root.configure(bg="#f5f5f5")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self._build_ui()
        self._bind_keys()
        self.load_row(0)
        self._update_video()

    def _load_rows(self, path: Path):
        with path.open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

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
        top_frame = tk.Frame(self.root, bg="#f5f5f5")
        top_frame.pack(fill="both", expand=False, padx=12, pady=(12, 8))

        header = tk.Label(
            top_frame,
            text="borderline 9 詞人工抽查",
            font=("Microsoft JhengHei UI", 20, "bold"),
            bg="#f5f5f5",
            anchor="w",
        )
        header.pack(fill="x")

        subheader = tk.Label(
            top_frame,
            text="空白鍵：儲存並切到下一筆　　左方向鍵：上一筆　　P：播放/暫停　　S：儲存",
            font=("Microsoft JhengHei UI", 11),
            bg="#f5f5f5",
            fg="#444444",
            anchor="w",
        )
        subheader.pack(fill="x", pady=(4, 0))

        self.video_label = tk.Label(
            self.root,
            bg="black",
            width=VIDEO_WIDTH,
            height=VIDEO_HEIGHT,
            relief="solid",
            bd=1,
        )
        self.video_label.pack(padx=12, pady=(0, 10))

        bottom_frame = tk.Frame(self.root, bg="#f5f5f5")
        bottom_frame.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        info_box = tk.LabelFrame(
            bottom_frame,
            text="樣本資訊",
            font=("Microsoft JhengHei UI", 12, "bold"),
            bg="#f5f5f5",
            padx=10,
            pady=8,
        )
        info_box.pack(fill="x", pady=(0, 10))

        tk.Label(
            info_box,
            textvariable=self.progress_var,
            font=("Microsoft JhengHei UI", 12, "bold"),
            bg="#f5f5f5",
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            info_box,
            textvariable=self.info_var,
            font=("Consolas", 10),
            bg="#f5f5f5",
            justify="left",
            anchor="w",
        ).pack(fill="x", pady=(6, 2))
        tk.Label(
            info_box,
            textvariable=self.video_state_var,
            font=("Microsoft JhengHei UI", 10),
            bg="#f5f5f5",
            fg="#333333",
            anchor="w",
        ).pack(fill="x")

        review_box = tk.LabelFrame(
            bottom_frame,
            text="人工判定欄位",
            font=("Microsoft JhengHei UI", 12, "bold"),
            bg="#f5f5f5",
            padx=10,
            pady=10,
        )
        review_box.pack(fill="x", pady=(0, 10))

        self._add_radio_row(review_box, "手勢正確 sign_correct", self.sign_correct_var, ["yes", "no", "uncertain"], ["是", "否", "不確定"], 0)
        self._add_radio_row(review_box, "取景正常 framing_ok", self.framing_ok_var, ["yes", "no"], ["是", "否"], 1)
        self._add_radio_row(review_box, "動作完整 motion_complete", self.motion_complete_var, ["yes", "no"], ["是", "否"], 2)
        self._add_radio_row(review_box, "畫質可用 quality_ok", self.quality_ok_var, ["yes", "no"], ["是", "否"], 3)
        self._add_radio_row(review_box, "混淆風險 confusion_risk", self.confusion_risk_var, ["low", "medium", "high"], ["低", "中", "高"], 4)

        note_box = tk.LabelFrame(
            bottom_frame,
            text="審查備註 reviewer_note",
            font=("Microsoft JhengHei UI", 12, "bold"),
            bg="#f5f5f5",
            padx=10,
            pady=8,
        )
        note_box.pack(fill="both", expand=True, pady=(0, 10))

        self.note_text = tk.Text(note_box, height=7, font=("Microsoft JhengHei UI", 11))
        self.note_text.pack(fill="both", expand=True)

        action_frame = tk.Frame(bottom_frame, bg="#f5f5f5")
        action_frame.pack(fill="x")

        tk.Button(action_frame, text="上一筆", font=("Microsoft JhengHei UI", 11), command=self.prev_row, width=10).pack(side="left")
        tk.Button(action_frame, text="播放/暫停", font=("Microsoft JhengHei UI", 11), command=self.toggle_play, width=10).pack(side="left", padx=(8, 0))
        tk.Button(action_frame, text="重新播放", font=("Microsoft JhengHei UI", 11), command=self.restart_video, width=10).pack(side="left", padx=(8, 0))
        tk.Button(action_frame, text="儲存", font=("Microsoft JhengHei UI", 11), command=self.save_current_row, width=10).pack(side="left", padx=(8, 0))
        tk.Button(action_frame, text="下一筆", font=("Microsoft JhengHei UI", 11), command=self.next_row, width=10).pack(side="left", padx=(8, 0))

        tk.Label(
            bottom_frame,
            textvariable=self.status_var,
            font=("Microsoft JhengHei UI", 10),
            bg="#f5f5f5",
            fg="#006400",
            anchor="w",
        ).pack(fill="x", pady=(8, 0))

    def _add_radio_row(self, parent, title, variable, values, labels, row):
        frame = tk.Frame(parent, bg="#f5f5f5")
        frame.grid(row=row, column=0, sticky="w", pady=4)
        tk.Label(
            frame,
            text=title,
            font=("Microsoft JhengHei UI", 11),
            bg="#f5f5f5",
            width=28,
            anchor="w",
        ).pack(side="left")
        for value, label in zip(values, labels):
            tk.Radiobutton(
                frame,
                text=label,
                variable=variable,
                value=value,
                font=("Microsoft JhengHei UI", 11),
                bg="#f5f5f5",
            ).pack(side="left", padx=(0, 14))

    def _bind_keys(self):
        self.root.bind("<space>", self.on_space_next)
        self.root.bind("<Left>", lambda event: self.prev_row())
        self.root.bind("<Right>", lambda event: self.next_row())
        self.root.bind("<Key-p>", lambda event: self.toggle_play())
        self.root.bind("<Key-P>", lambda event: self.toggle_play())
        self.root.bind("<Key-s>", lambda event: self.save_current_row())
        self.root.bind("<Key-S>", lambda event: self.save_current_row())

    def load_row(self, index: int):
        self.index = max(0, min(index, len(self.rows) - 1))
        row = self.rows[self.index]
        self.sign_correct_var.set(row.get("sign_correct", ""))
        self.framing_ok_var.set(row.get("framing_ok", ""))
        self.motion_complete_var.set(row.get("motion_complete", ""))
        self.quality_ok_var.set(row.get("quality_ok", ""))
        self.confusion_risk_var.set(row.get("confusion_risk", ""))
        self.note_text.delete("1.0", "end")
        self.note_text.insert("1.0", row.get("reviewer_note", ""))

        info_lines = [
            f"gloss={row.get('gloss', '')}    video_id={row.get('video_id', '')}    signer_id={row.get('signer_id', '')}",
            f"split={row.get('split', '')}    source={row.get('source', '')}    狀態={row.get('basic_status', '')}",
            f"frame_start={row.get('frame_start', '')}    frame_end={row.get('frame_end', '')}    檔案大小={row.get('file_size_bytes', '')}",
            f"url={row.get('url', '')}",
            f"local_path={row.get('local_path', '')}",
        ]
        self.info_var.set("\n".join(info_lines))
        self.progress_var.set(f"第 {self.index + 1} / {len(self.rows)} 筆")

        self._open_video(Path(row.get("local_path", "")))
        self.status_var.set("")

    def _open_video(self, path: Path):
        if self.cap is not None:
            self.cap.release()
        self.current_frame = None
        self.playing = True

        if not path.exists():
            self.cap = None
            self.video_label.configure(image="", text="找不到影片檔案", fg="white", font=("Microsoft JhengHei UI", 20, "bold"))
            self.video_state_var.set(f"影片狀態：找不到檔案 - {path}")
            return

        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            self.cap = None
            self.video_label.configure(image="", text="影片無法開啟", fg="white", font=("Microsoft JhengHei UI", 20, "bold"))
            self.video_state_var.set(f"影片狀態：無法開啟 - {path}")
            return

        self.video_label.configure(text="")
        self.video_state_var.set(f"影片狀態：已載入 - {path}")

    def _update_video(self):
        if self.cap is not None and self.playing:
            ok, frame = self.cap.read()
            if not ok:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
            if ok:
                self.current_frame = frame
        if self.current_frame is not None:
            frame = self._resize_frame(self.current_frame, VIDEO_WIDTH, VIDEO_HEIGHT)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(frame)
            photo = ImageTk.PhotoImage(image=image)
            self.video_label.configure(image=photo)
            self.video_label.image = photo
        self.root.after(FRAME_DELAY_MS, self._update_video)

    def _resize_frame(self, frame, max_width, max_height):
        height, width = frame.shape[:2]
        scale = min(max_width / width, max_height / height)
        new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
        return cv2.resize(frame, new_size)

    def save_current_row(self):
        row = self.rows[self.index]
        row["sign_correct"] = self.sign_correct_var.get()
        row["framing_ok"] = self.framing_ok_var.get()
        row["motion_complete"] = self.motion_complete_var.get()
        row["quality_ok"] = self.quality_ok_var.get()
        row["confusion_risk"] = self.confusion_risk_var.get()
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

    def toggle_play(self):
        self.playing = not self.playing
        self.status_var.set("播放中" if self.playing else "已暫停")

    def restart_video(self):
        if self.cap is not None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.playing = True
            self.status_var.set("已從開頭重新播放")

    def on_space_next(self, event):
        self.next_row()
        return "break"

    def on_close(self):
        try:
            self.save_current_row()
        except Exception as exc:
            if not messagebox.askyesno("關閉確認", f"儲存時發生問題：{exc}\n仍要關閉嗎？"):
                return
        if self.cap is not None:
            self.cap.release()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="borderline 9 詞人工抽查影片工具")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="人工抽查表 CSV 路徑")
    args = parser.parse_args()

    if not args.csv.exists():
        raise FileNotFoundError(f"找不到 CSV：{args.csv}")

    root = tk.Tk()
    ReviewApp(root, args.csv)
    root.mainloop()


if __name__ == "__main__":
    main()
