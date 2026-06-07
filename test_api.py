import urllib.request
import urllib.error
import json

req = urllib.request.Request('http://127.0.0.1:8000/train', method='POST')
try:
    res = urllib.request.urlopen(req)
    print("SUCCESS:", res.read().decode())
except urllib.error.HTTPError as e:
    print("ERROR CODE:", e.code)
    print("ERROR BODY:", e.read().decode())
except Exception as ex:
    print("OTHER ERROR:", str(ex))
