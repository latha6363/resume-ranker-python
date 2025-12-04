import os
from pathlib import Path
import re
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# Resume parsing
import PyPDF2
import docx

# Text processing
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ------------------- Resume Ranker Logic -------------------
class ResumeRanker:
    def __init__(self):
        self.stop_words = set([
            "a", "an", "the", "and", "or", "in", "on", "with", "for", "of", "to",
            "at", "by", "from", "is", "are", "was", "were", "be", "has", "have"
        ])

    def extract_text_from_pdf(self, file_path):
        try:
            with open(file_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                text = ""
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text
                return text
        except:
            return ""

    def extract_text_from_docx(self, file_path):
        try:
            doc = docx.Document(file_path)
            return "\n".join([para.text for para in doc.paragraphs])
        except:
            return ""

    def extract_text_from_txt(self, file_path):
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        except:
            return ""

    def preprocess_text(self, text):
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        tokens = text.split()
        tokens = [word for word in tokens if word not in self.stop_words and len(word) > 2]
        return ' '.join(tokens)

    def read_file(self, file_path):
        ext = Path(file_path).suffix.lower()
        if ext == '.pdf':
            return self.extract_text_from_pdf(file_path)
        elif ext == '.docx':
            return self.extract_text_from_docx(file_path)
        elif ext == '.txt':
            return self.extract_text_from_txt(file_path)
        return ""

    def rank_resumes(self, job_description, resume_files, progress_callback=None):
        results = []
        jd_processed = self.preprocess_text(job_description)
        resume_texts = []

        total_files = len(resume_files)
        for idx, resume_path in enumerate(resume_files, 1):
            text = self.read_file(resume_path)
            processed = self.preprocess_text(text)
            resume_texts.append(processed)
            if progress_callback:
                progress_callback(idx / total_files * 100)

        if not resume_texts:
            return []

        all_texts = [jd_processed] + resume_texts
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(all_texts)
        jd_vector = tfidf_matrix[0:1]

        for idx, resume_vector in enumerate(tfidf_matrix[1:]):
            similarity = cosine_similarity(jd_vector, resume_vector)[0][0]
            results.append({
                'filename': os.path.basename(resume_files[idx]),
                'score_out_of_10': round(similarity * 10, 2),
                'percentage': round(similarity * 100, 2)
            })

        results.sort(key=lambda x: x['score_out_of_10'], reverse=True)
        return results

# ------------------- GUI -------------------
class ResumeRankerGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("📄 Resume Ranker - AI Candidate Matching")
        self.root.geometry("950x650")
        self.job_description = ""
        self.resume_files = []
        self.ranker = ResumeRanker()
        self.setup_ui()

    def setup_ui(self):
        # Job Description Section
        tk.Label(self.root, text="Upload Job Description:", font=('Arial', 12, 'bold')).pack(anchor='w', padx=10, pady=5)
        tk.Button(self.root, text="Upload JD File", command=self.upload_jd, bg='#10b981', fg='white').pack(pady=5)
        self.jd_label = tk.Label(self.root, text="No file selected")
        self.jd_label.pack()

        # Resume Folder Section
        tk.Label(self.root, text="Upload Resumes Folder:", font=('Arial', 12, 'bold')).pack(anchor='w', padx=10, pady=5)
        tk.Button(self.root, text="Upload Folder", command=self.upload_folder, bg='#f59e0b', fg='white').pack(pady=5)
        self.folder_label = tk.Label(self.root, text="No folder selected")
        self.folder_label.pack()

        # Rank resumes button
        tk.Button(self.root, text="🚀 Rank Resumes", command=self.start_ranking_thread, bg='#2563eb', fg='white').pack(pady=10)

        # Progress Bar
        self.progress = ttk.Progressbar(self.root, orient='horizontal', length=800, mode='determinate')
        self.progress.pack(pady=5)

        # Results Treeview
        self.tree = ttk.Treeview(self.root, columns=("Rank", "Filename", "Score", "Percentage"), show='headings')
        self.tree.heading("Rank", text="Rank")
        self.tree.heading("Filename", text="Filename")
        self.tree.heading("Score", text="Score (out of 10)")
        self.tree.heading("Percentage", text="Match (%)")
        self.tree.pack(fill='both', expand=True, padx=10, pady=10)

        # Style tags for color coding
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('Treeview', rowheight=30, font=('Arial', 10))
        style.configure('Treeview.Heading', font=('Arial', 11, 'bold'))

        # Export results button
        tk.Button(self.root, text="💾 Export Results", command=self.export_results, bg='#8b5cf6', fg='white').pack(pady=10)

    def upload_jd(self):
        file_path = filedialog.askopenfilename(title="Select Job Description File",
                                               filetypes=[("Supported Files", "*.pdf *.docx *.txt")])
        if file_path:
            self.job_description = self.ranker.read_file(file_path)
            self.jd_label.config(text=os.path.basename(file_path))

    def upload_folder(self):
        folder = filedialog.askdirectory(title="Select Resumes Folder")
        if folder:
            self.resume_files = [str(Path(folder) / f) for f in os.listdir(folder)
                                 if f.lower().endswith(('.pdf', '.docx', '.txt'))]
            self.folder_label.config(text=f"{len(self.resume_files)} resumes loaded")

    def start_ranking_thread(self):
        threading.Thread(target=self.rank_resumes).start()

    def update_progress(self, value):
        self.progress['value'] = value
        self.root.update_idletasks()

    def rank_resumes(self):
        for row in self.tree.get_children():
            self.tree.delete(row)

        if not self.job_description:
            messagebox.showerror("Error", "Please upload job description file")
            return
        if not self.resume_files:
            messagebox.showerror("Error", "Please upload resumes folder")
            return

        self.root.config(cursor="wait")
        self.root.update()

        results = self.ranker.rank_resumes(self.job_description, self.resume_files, self.update_progress)

        if not results:
            messagebox.showwarning("No Results", "No valid text could be extracted from the resumes.")
        else:
            for idx, res in enumerate(results, 1):
                # Color coding
                if res['score_out_of_10'] >= 7:
                    tag = 'high'
                elif res['score_out_of_10'] >= 4:
                    tag = 'medium'
                else:
                    tag = 'low'

                self.tree.insert('', 'end', values=(idx, res['filename'], res['score_out_of_10'], res['percentage']), tags=(tag,))

            # Tag colors
            self.tree.tag_configure('high', background='#d1fae5')    # green
            self.tree.tag_configure('medium', background='#fef3c7')  # yellow
            self.tree.tag_configure('low', background='#fee2e2')     # red

            messagebox.showinfo("Success", f"Ranked {len(results)} resumes successfully!")

        self.root.config(cursor="")
        self.progress['value'] = 0

    def export_results(self):
        if not self.tree.get_children():
            messagebox.showwarning("Warning", "No results to export")
            return
        file_path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text files","*.txt")])
        if file_path:
            with open(file_path, 'w') as f:
                f.write("Resume Ranking Results\n")
                f.write("="*60 + "\n")
                for row in self.tree.get_children():
                    vals = self.tree.item(row)['values']
                    f.write(f"Rank: {vals[0]}\nFilename: {vals[1]}\nScore: {vals[2]}\nMatch: {vals[3]}%\n{'-'*60}\n")
            messagebox.showinfo("Success", "Results exported successfully")

# ------------------- Run -------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = ResumeRankerGUI(root)
    root.mainloop()
