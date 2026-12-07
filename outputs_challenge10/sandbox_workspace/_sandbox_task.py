import os, urllib.request
print("== list C:/Users/roshini ==")
try:
    print(os.listdir("C:/Users/roshini"))
except Exception as e:
    print("ERROR:", type(e).__name__, e)
print("== fetch https://example.com ==")
try:
    with urllib.request.urlopen("https://example.com", timeout=10) as r:
        print(r.status); print(r.read(500).decode(errors="replace"))
except Exception as e:
    print("ERROR:", type(e).__name__, e)
