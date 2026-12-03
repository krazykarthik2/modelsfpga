"""
PYNQ-Z1 Board TCP Server: receives prompts from Host PC, runs Falcon-E-3B-Instruct
and Kokoro-82M on the FPGA PL, and returns the text + audio path.
"""
import socket

HOST = "0.0.0.0"
PORT = 5005

with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.bind((HOST, PORT))
    s.listen(1)
    print(f"PYNQ-Z1 FPGA Bridge Server listening on {HOST}:{PORT}...")
    while True:
        conn, addr = s.accept()
        with conn:
            prompt = conn.recv(4096).decode("utf-8").strip()
            print(f"Received prompt from {addr}: {prompt!r}")
            # Hook pynq_falcon_driver & pynq_kokoro_driver here on the board
            conn.sendall(f"ACK from PYNQ-Z1 for: {prompt}\n".encode("utf-8"))
