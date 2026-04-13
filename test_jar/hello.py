import tkinter as tk
from tkinter import scrolledtext, messagebox
import threading
import os
from groq import Groq

class ChatGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Hello world")
        self.root.geometry("600x700")
        

def main():
    root = tk.Tk()
    app = ChatGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()