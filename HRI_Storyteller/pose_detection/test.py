import socket, json
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.settimeout(12)
s.sendto(json.dumps({"target_pose": "CLAPPING_PLAIN", "lookback_seconds": 5, "lookahead_seconds": 5}).encode(), ("127.0.0.1", 5006))
print(s.recvfrom(1024))