"""
Host PC <-> PYNQ-Z1 TCP Bridge Client.
Sends a text prompt from your laptop to the PYNQ-Z1 board and receives
the LLM response + synthesized Kokoro .wav audio.
"""
import socket
import sys

PYNQ_IP = sys.argv[1] if len(sys.argv) > 1 else "192.168.2.99"
PORT = 5005
PROMPT = sys.argv[2] if len(sys.argv) > 2 else "Pitch our offline clinic voice assistant."

with socket.create_connection((PYNQ_IP, PORT), timeout=60) as sock:
    sock.sendall((PROMPT + "\n").encode("utf-8"))
    resp = sock.recv(65536).decode("utf-8", errors="replace")
    print("PYNQ-Z1 Response:\n", resp)
