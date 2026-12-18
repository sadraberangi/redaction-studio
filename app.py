from dataclasses import dataclass, field, replace
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
import os
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from detectors import CATEGORIES, Detectors
from media import Cancelled, Options, Result, preview, process_file
from speech import LANGUAGES, ReviewSkipped, SpeechProcessor


INK = '#182729'
ACCENT = '#12685b'
BACKGROUND = '#eef3f1'
PANEL = '#ffffff'
MUTED = '#496463'
REPLACE_SPEECH = 'Replace speech'
MUTE_AUDIO = 'Mute all audio'
KEEP_AUDIO = 'Keep original audio'


@dataclass
class Item:
    path: Path
    masks: list = field(default_factory=list)
    result: Result | None = None
    detail: str = 'Ready to process.'


def open_path(path):
    if sys.platform == 'win32':
        os.startfile(path)
    else:
        subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', str(path)])


class MaskEditor(tk.Toplevel):
    def __init__(self, parent, image, is_video, masks, save):
        super().__init__(parent)
        self.title('Manual masks')
        self.configure(background=BACKGROUND, padx=16, pady=14)
        self.transient(parent)
        self.grab_set()
        self.masks = masks.copy()
        self.save = save
        self.drag_start = None
        self.selection = None
        size = min(830, self.winfo_screenwidth() - 85), min(520, self.winfo_screenheight() - 185)
        image.thumbnail(size, Image.Resampling.LANCZOS)
        self.width, self.height = image.size
        self.photo = ImageTk.PhotoImage(image, master=self)
        note = 'These rectangles stay in the same position throughout the video.' if is_video else 'Drag a rectangle over anything you want to cover.'
        ttk.Label(self, text=note, style='Hint.TLabel').pack(anchor='w', pady=(0, 10))
        self.canvas = tk.Canvas(self, width=self.width, height=self.height, highlightthickness=0, cursor='crosshair')
        self.canvas.pack()
        self.canvas.create_image(0, 0, image=self.photo, anchor='nw')
        self.canvas.bind('<ButtonPress-1>', self.press)
        self.canvas.bind('<B1-Motion>', self.move)
        self.canvas.bind('<ButtonRelease-1>', self.release)
        actions = ttk.Frame(self)
        actions.pack(fill='x', pady=(12, 0))
        ttk.Button(actions, text='Undo last', command=self.undo).pack(side='left')
        ttk.Button(actions, text='Clear', command=self.clear).pack(side='left', padx=6)
        ttk.Button(actions, text='Save masks', style='Primary.TButton', command=self.finish).pack(side='right')
        ttk.Button(actions, text='Cancel', command=self.destroy).pack(side='right', padx=6)
        self.redraw()

    def position(self, event):
        return min(self.width, max(0, event.x)), min(self.height, max(0, event.y))

    def press(self, event):
        self.drag_start = self.position(event)
        self.selection = self.canvas.create_rectangle(*self.drag_start, *self.drag_start, outline='#61f9c8', width=2)

    def move(self, event):
        if self.drag_start is not None:
            self.canvas.coords(self.selection, *self.drag_start, *self.position(event))

    def release(self, event):
        if self.drag_start is None:
            return
        x, y = self.position(event)
        x0, y0 = self.drag_start
        left, right = sorted((x, x0))
        top, bottom = sorted((y, y0))
        if right - left >= 3 and bottom - top >= 3:
            self.masks.append((left / self.width, top / self.height, right / self.width, bottom / self.height))
        self.canvas.delete(self.selection)
        self.drag_start, self.selection = None, None
        self.redraw()

    def redraw(self):
        self.canvas.delete('mask')
        for left, top, right, bottom in self.masks:
            self.canvas.create_rectangle(left * self.width, top * self.height, right * self.width, bottom * self.height,
                                         fill='black', outline='#61f9c8', width=1, tags='mask')

    def undo(self):
        if self.masks:
            self.masks.pop()
            self.redraw()

    def clear(self):
        self.masks.clear()
        self.redraw()

    def finish(self):
        self.save(self.masks)
        self.destroy()


def timestamp(seconds):
    minutes, remaining = divmod(seconds, 60)
    return f'{int(minutes):02d}:{remaining:04.1f}'


class TranscriptReview(tk.Toplevel):
    def __init__(self, parent, filename, language, segments, respond):
        super().__init__(parent)
        self.title('Review transcript')
        self.geometry('790x500')
        self.minsize(630, 400)
        self.configure(background=BACKGROUND, padx=16, pady=14)
        self.transient(parent)
        self.grab_set()
        self.rows = list(segments)
        self.current = None
        self.respond = respond
        self.protocol('WM_DELETE_WINDOW', lambda: self.finish(None))

        ttk.Label(self, text=filename, font=('Segoe UI', 14, 'bold')).pack(anchor='w')
        ttk.Label(self, text='Review names, addresses and other private details. Clear a segment to silence it.',
                  style='Hint.TLabel', wraplength=670).pack(anchor='w', pady=(3, 10))

        table = ttk.Frame(self)
        table.pack(fill='both', expand=True)
        self.tree = ttk.Treeview(table, columns=('time', 'text', 'note'), show='headings', selectmode='browse')
        for key, label, width in [('time', 'Start', 65), ('text', 'Transcript', 460), ('note', 'Review', 168)]:
            self.tree.heading(key, text=label, anchor='w')
            self.tree.column(key, width=width, stretch=key == 'text')
        scrollbar = ttk.Scrollbar(table, orient='vertical', command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        self.tree.pack(side='left', fill='both', expand=True)
        for index, segment in enumerate(self.rows):
            self.tree.insert('', 'end', iid=str(index), values=(timestamp(segment.start), segment.text, segment.note))

        editor_label = ttk.Label(self, text='Edit selected segment')
        editor_label.pack(anchor='w', pady=(9, 2))
        self.editor = tk.Text(self, height=3, wrap='word', font=('Segoe UI', 11), undo=True)
        self.editor.pack(fill='x')
        self.editor.tag_configure('transcript', justify='right' if language == 'fa' else 'left')
        self.tree.bind('<<TreeviewSelect>>', lambda _event: self.select())
        self.tree.selection_set('0')
        self.tree.focus('0')
        self.select()

        actions = ttk.Frame(self)
        actions.pack(fill='x', pady=(10, 0))
        ttk.Button(actions, text='Clear selected segment', command=self.clear).pack(side='left')
        ttk.Button(actions, text='Use this transcript', style='Primary.TButton', command=self.accept).pack(side='right')
        ttk.Button(actions, text='Skip this file', command=lambda: self.finish(None)).pack(side='right', padx=8)

    def save_segment(self):
        if self.current is None:
            return
        text = self.editor.get('1.0', 'end-1c').strip()
        segment = self.rows[self.current]
        note = segment.note if text == segment.text else ('Edited' if text else 'Silenced')
        self.rows[self.current] = replace(segment, text=text, note=note)
        self.tree.set(str(self.current), 'text', text)
        self.tree.set(str(self.current), 'note', note)

    def select(self):
        selection = self.tree.selection()
        if not selection or int(selection[0]) == self.current:
            return
        self.save_segment()
        self.current = int(selection[0])
        self.editor.delete('1.0', 'end')
        self.editor.insert('1.0', self.rows[self.current].text, 'transcript')
        self.editor.edit_reset()

    def clear(self):
        self.editor.delete('1.0', 'end')
        self.save_segment()

    def accept(self):
        self.save_segment()
        self.finish(self.rows)

    def finish(self, result):
        self.respond(result)
        self.destroy()


class App:
    def __init__(self, root):
        self.root = root
        self.items = {}
        self.events = Queue()
        self.stop = Event()
        self.active = False
        self.close_after_cancel = False
        self.folder = tk.StringVar()
        self.status = tk.StringVar(value='Add photos or videos to begin.')
        self.detail = tk.StringVar(value='Choose a file to see its processing details.')
        self.categories = {key: tk.BooleanVar(value=True) for key in CATEGORIES}
        self.audio_mode = tk.StringVar(value=REPLACE_SPEECH)
        self.language = tk.StringVar(value=next(iter(LANGUAGES)))
        self.redact_spoken = tk.BooleanVar(value=True)
        self.review_window = None
        root.title('Redaction Studio')
        root.geometry('920x720')
        root.minsize(720, 640)
        root.configure(background=BACKGROUND)
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.build()
        root.after(100, self.poll)

    def build(self):
        style = ttk.Style(self.root)
        style.theme_use('clam')
        style.configure('.', font=('Segoe UI', 10), foreground=INK, background=BACKGROUND)
        style.configure('TFrame', background=BACKGROUND)
        style.configure('Panel.TFrame', background=PANEL)
        style.configure('TButton', background='#e3edeb', padding=(12, 6), borderwidth=0)
        style.map('TButton', background=[('active', '#cfe2df')])
        style.configure('Primary.TButton', foreground='white', background=ACCENT, padding=(15, 7))
        style.map('Primary.TButton', background=[('disabled', '#95b3ac'), ('active', '#0c5549')])
        style.configure('Hint.TLabel', foreground=MUTED)
        style.configure('Panel.TLabel', background=PANEL)
        style.configure('Panel.TCheckbutton', background=PANEL, padding=(1, 4))
        style.map('Panel.TCheckbutton', background=[('active', PANEL)])
        style.configure('Treeview', background=PANEL, fieldbackground=PANEL, rowheight=27, borderwidth=0)
        style.configure('Treeview.Heading', background='#e3edeb', padding=5, relief='flat')
        style.map('Treeview', background=[('selected', '#d2ebe5')], foreground=[('selected', INK)])
        style.configure('Horizontal.TProgressbar', background=ACCENT, troughcolor='#d9e7e2', borderwidth=0)

        header = tk.Frame(self.root, bg='#153534', padx=24, pady=16)
        header.pack(fill='x')
        tk.Label(header, text='Redaction Studio', font=('Segoe UI', 24, 'bold'), fg='white', bg='#153534').pack(anchor='w')
        tk.Label(header, text='Batch privacy redaction for images and video · Local processing',
                 font=('Segoe UI', 10), fg='#c7e4dc', bg='#153534').pack(anchor='w')

        body = ttk.Frame(self.root, padding=(22, 14, 22, 12))
        body.pack(fill='both', expand=True)
        actions = ttk.Frame(body)
        actions.pack(fill='x', pady=(0, 8))
        self.add = ttk.Button(actions, text='Add files', command=self.add_files)
        self.add.pack(side='left')
        self.remove = ttk.Button(actions, text='Remove selected', command=self.remove_files)
        self.remove.pack(side='left', padx=6)
        self.edit = ttk.Button(actions, text='Manual masks', command=self.edit_masks)
        self.edit.pack(side='left')
        self.open = ttk.Button(actions, text='Open output', command=self.open_output)
        self.open.pack(side='right')

        table = ttk.Frame(body)
        table.pack(fill='both', expand=True)
        self.tree = ttk.Treeview(table, columns=('file', 'manual', 'status'), show='headings', height=6)
        for key, label, width, minimum in [('file', 'File', 490, 220), ('manual', 'Manual masks', 110, 97), ('status', 'Status', 200, 125)]:
            self.tree.heading(key, text=label, anchor='w')
            self.tree.column(key, width=width, minwidth=minimum, stretch=key == 'file')
        scrollbar = ttk.Scrollbar(table, orient='vertical', command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        self.tree.bind('<<TreeviewSelect>>', lambda _event: self.selection_changed())
        self.tree.bind('<Double-1>', lambda _event: self.open_output())
        ttk.Label(body, textvariable=self.detail, style='Hint.TLabel', wraplength=670).pack(fill='x', pady=(7, 9))

        panel = ttk.Frame(body, style='Panel.TFrame', padding=(12, 9))
        panel.pack(fill='x')
        ttk.Label(panel, text='Visual redaction', style='Panel.TLabel', font=('Segoe UI', 10, 'bold')).pack(anchor='w')
        choices = ttk.Frame(panel, style='Panel.TFrame')
        choices.pack(fill='x', pady=(3, 0))
        self.checks = []
        for key, label in CATEGORIES.items():
            check = ttk.Checkbutton(choices, text=label, variable=self.categories[key], style='Panel.TCheckbutton')
            check.pack(side='left', padx=(0, 14))
            self.checks.append(check)
        ttk.Label(panel, style='Panel.TLabel', text='Masks are solid black. Review exports before sharing.').pack(anchor='w')

        audio = ttk.Frame(body, style='Panel.TFrame', padding=(12, 8))
        audio.pack(fill='x', pady=(6, 0))
        ttk.Label(audio, text='Video audio', style='Panel.TLabel', font=('Segoe UI', 10, 'bold')).pack(side='left', padx=(0, 10))
        self.audio_choice = ttk.Combobox(audio, textvariable=self.audio_mode,
                                         values=(REPLACE_SPEECH, MUTE_AUDIO, KEEP_AUDIO), state='readonly', width=19)
        self.audio_choice.pack(side='left')
        self.speech_options = ttk.Frame(audio, style='Panel.TFrame')
        self.language_choice = ttk.Combobox(self.speech_options, textvariable=self.language, values=tuple(LANGUAGES),
                                            state='readonly', width=20)
        self.language_choice.pack(side='left', padx=9)
        self.redact_check = ttk.Checkbutton(self.speech_options, text='Review & redact spoken details',
                                           variable=self.redact_spoken, style='Panel.TCheckbutton')
        self.redact_check.pack(side='left')
        self.audio_choice.bind('<<ComboboxSelected>>', lambda _event: self.update_audio_options())
        self.update_audio_options()

        destination = ttk.Frame(body)
        destination.pack(fill='x', pady=(11, 8))
        ttk.Label(destination, text='Output folder').pack(side='left', padx=(0, 9))
        self.entry = ttk.Entry(destination, textvariable=self.folder)
        self.entry.pack(side='left', fill='x', expand=True)
        self.browse = ttk.Button(destination, text='Choose…', command=self.choose_folder)
        self.browse.pack(side='left', padx=(8, 0))

        footer = ttk.Frame(body)
        footer.pack(fill='x', pady=(2, 0))
        self.run = ttk.Button(footer, text='Redact files', style='Primary.TButton', command=self.start)
        self.run.pack(side='right')
        self.cancel = ttk.Button(footer, text='Cancel batch', command=self.cancel_batch)
        self.cancel.pack(side='right', padx=(0, 7))
        self.bar = ttk.Progressbar(footer, maximum=100, mode='determinate')
        self.bar.pack(fill='x', padx=(0, 12), pady=(3, 2))
        ttk.Label(footer, textvariable=self.status, style='Hint.TLabel', wraplength=490).pack(anchor='w')
        self.set_active(False)

    def add_files(self):
        names = filedialog.askopenfilenames(parent=self.root, title='Add images or videos', filetypes=[('All files', '*.*')])
        existing = {item.path for item in self.items.values()}
        for name in names:
            path = Path(name).resolve()
            if path in existing:
                continue
            iid = self.tree.insert('', 'end', values=(path.name, 0, 'Queued'))
            existing.add(path)
            self.items[iid] = Item(path)
            if not self.folder.get():
                self.folder.set(str(path.parent / 'redacted'))
        if names:
            self.status.set(f'{len(self.items)} file(s) in the queue.')
            self.selection_changed()

    def remove_files(self):
        if self.active:
            return
        for iid in self.tree.selection():
            self.tree.delete(iid)
            self.items.pop(iid)
        self.status.set(f'{len(self.items)} file(s) in the queue.')
        self.selection_changed()

    def selection_changed(self):
        selected = self.tree.selection()
        item = self.items.get(selected[0]) if len(selected) == 1 else None
        self.detail.set(item.detail if item else 'Choose one file to see its processing details.')
        self.open.configure(state='normal' if item and item.result else 'disabled')
        self.edit.configure(state='normal' if item and not self.active else 'disabled')
        self.remove.configure(state='normal' if selected and not self.active else 'disabled')
        self.run.configure(state='normal' if self.items and not self.active else 'disabled')

    def edit_masks(self):
        selected = self.tree.selection()
        if self.active or len(selected) != 1:
            return
        iid = selected[0]
        item = self.items[iid]
        try:
            image, is_video = preview(item.path)
        except Exception as error:
            messagebox.showerror('Preview unavailable', str(error), parent=self.root)
            return

        def remember(masks):
            item.masks = masks
            item.result = None
            item.detail = 'Manual masks saved. Redact the file to apply your changes.'
            self.tree.item(iid, values=(item.path.name, len(masks), 'Queued'))
            self.selection_changed()

        MaskEditor(self.root, image, is_video, item.masks, remember)

    def open_output(self):
        selected = self.tree.selection()
        item = self.items.get(selected[0]) if len(selected) == 1 else None
        if item and item.result:
            try:
                open_path(item.result.path)
            except OSError as error:
                messagebox.showerror('Cannot open output', str(error), parent=self.root)

    def choose_folder(self):
        folder = filedialog.askdirectory(parent=self.root, title='Choose output folder')
        if folder:
            self.folder.set(folder)

    def set_active(self, active):
        self.active = active
        for widget in [self.add, self.entry, self.browse, *self.checks]:
            widget.configure(state='disabled' if active else 'normal')
        self.audio_choice.configure(state='disabled' if active else 'readonly')
        self.language_choice.configure(state='disabled' if active else 'readonly')
        self.redact_check.configure(state='disabled' if active else 'normal')
        self.cancel.configure(state='normal' if active else 'disabled')
        self.selection_changed()

    def update_audio_options(self):
        if self.audio_mode.get() == REPLACE_SPEECH:
            self.speech_options.pack(side='left')
        else:
            self.speech_options.pack_forget()

    def start(self):
        path = self.folder.get().strip()
        if not self.items or self.active:
            return
        if not path:
            messagebox.showinfo('Choose output folder', 'Select a destination for the redacted copies.', parent=self.root)
            return
        categories = tuple(key for key, option in self.categories.items() if option.get())
        audio = self.audio_mode.get()
        if not categories and audio == KEEP_AUDIO and not any(item.masks for item in self.items.values()):
            messagebox.showinfo('Choose a redaction', 'Select a category, add a manual mask or choose an audio redaction.', parent=self.root)
            return
        folder = Path(path).expanduser().resolve()
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            messagebox.showerror('Cannot use output folder', str(error), parent=self.root)
            return
        for iid, item in self.items.items():
            self.tree.set(iid, 'status', 'Queued')
            item.result = None
            item.detail = 'Waiting for processing.'
        self.bar.configure(value=0)
        self.stop.clear()
        self.set_active(True)
        self.status.set('Loading selected detectors…')
        options = Options(categories, mute=audio == MUTE_AUDIO, replace_speech=audio == REPLACE_SPEECH,
                          speech_language=LANGUAGES[self.language.get()], redact_spoken=self.redact_spoken.get())
        batch = [(iid, item.path, tuple(item.masks)) for iid, item in self.items.items()]
        Thread(target=self.worker, args=(batch, folder, options), daemon=True).start()

    def worker(self, batch, folder, options):
        detectors = Detectors()
        speech = SpeechProcessor() if options.replace_speech else None
        try:
            detectors.prepare(options.categories)
            for index, (iid, path, manual) in enumerate(batch):
                if self.stop.is_set():
                    break
                self.events.put(('begin', iid, index, len(batch)))
                try:
                    result = process_file(path, folder, options, detectors, manual=manual, stop=self.stop,
                                          progress=lambda frame, ratio: self.events.put(('progress', index, len(batch), frame, ratio)),
                                          speech=speech, review=lambda language, segments: self.request_review(path, language, segments),
                                          stage=lambda message: self.events.put(('stage', message)))
                    self.events.put(('result', iid, result))
                except Cancelled:
                    break
                except ReviewSkipped:
                    self.events.put(('skipped', iid))
                except Exception as error:
                    self.events.put(('error', iid, str(error)))
        except Exception as error:
            self.events.put(('setup_error', str(error)))
        finally:
            detectors.close()
            self.events.put(('finished', self.stop.is_set()))

    def request_review(self, path, language, segments):
        reply = Queue(maxsize=1)
        self.events.put(('review', path.name, language, segments, reply))
        while not self.stop.is_set():
            try:
                return reply.get(timeout=0.15)
            except Empty:
                continue
        raise Cancelled()

    def show_review(self, filename, language, segments, reply):
        if self.stop.is_set():
            return

        def respond(answer):
            self.review_window = None
            reply.put_nowait(answer)

        self.review_window = TranscriptReview(self.root, filename, language, segments, respond)

    def poll(self):
        try:
            while True:
                event, *args = self.events.get_nowait()
                if event == 'begin':
                    iid, index, total = args
                    self.tree.set(iid, 'status', 'Processing')
                    self.bar.configure(value=100 * index / total)
                    self.status.set(f'Processing file {index + 1} of {total}…')
                elif event == 'progress':
                    index, total, frame, ratio = args
                    self.bar.configure(value=100 * (index + (ratio or 0)) / total)
                    self.status.set(f'File {index + 1} of {total} · Frame {frame}')
                elif event == 'stage':
                    self.status.set(args[0])
                elif event == 'review':
                    self.show_review(*args)
                elif event == 'result':
                    iid, result = args
                    item = self.items[iid]
                    item.result = result
                    detected = any(result.counts.values())
                    self.tree.set(iid, 'status', 'Review output' if detected or result.audio else 'No visual matches')
                    labels = {**CATEGORIES, 'manual': 'Manual masks'}
                    counts = ', '.join(f'{labels[key]} {count}' for key, count in result.counts.items())
                    item.detail = f'{result.path.name} · {result.frames} frame(s) · {counts or "No visual detector selected"}'
                    if result.audio:
                        item.detail += f' · {result.audio}'
                    self.selection_changed()
                elif event == 'skipped':
                    iid = args[0]
                    self.items[iid].detail = 'Skipped during transcript review.'
                    self.tree.set(iid, 'status', 'Skipped')
                    self.selection_changed()
                elif event == 'error':
                    iid, error = args
                    self.items[iid].detail = error
                    self.tree.set(iid, 'status', 'Failed')
                    self.selection_changed()
                elif event == 'setup_error':
                    for iid, item in self.items.items():
                        item.detail = args[0]
                        self.tree.set(iid, 'status', 'Detector unavailable')
                    messagebox.showerror('Detector unavailable', args[0], parent=self.root)
                elif event == 'finished':
                    if self.close_after_cancel:
                        self.root.destroy()
                        return
                    for iid in self.items:
                        if self.tree.set(iid, 'status') in ('Processing', 'Queued'):
                            self.tree.set(iid, 'status', 'Cancelled')
                            self.items[iid].detail = 'No export was written for this file.'
                    completed = sum(item.result is not None for item in self.items.values())
                    self.set_active(False)
                    self.status.set(f'{"Batch stopped" if args[0] else "Batch finished"} · {completed} of {len(self.items)} file(s) exported.')
                    self.bar.configure(value=100 if not args[0] else self.bar['value'])
        except Empty:
            pass
        self.root.after(100, self.poll)

    def cancel_batch(self):
        self.stop.set()
        if self.review_window is not None:
            self.review_window.finish(None)
        self.cancel.configure(state='disabled')
        self.status.set('Stopping after the current processing step…')

    def close(self):
        if self.active:
            if messagebox.askyesno('Cancel current batch?', 'Finished exports will be kept.', parent=self.root):
                self.close_after_cancel = True
                self.cancel_batch()
        else:
            self.root.destroy()


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == '__main__':
    main()
