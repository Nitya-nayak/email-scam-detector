"""Training aur app dono isi preprocessing ko use karte hain."""
import re

# link, email address aur numbers model tak pahunchte hi nahi
REMOVE = re.compile(r'\[[^\]]*\]\([^)]*\)|https?://\S+|www\.\S+|\S+@\S+', re.I)

def handle_msg(txt):
    text = REMOVE.sub(' ', str(txt)).lower()
    text = re.sub(r'\botp\b|\burl\b|\bnum\b|\d+', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()
