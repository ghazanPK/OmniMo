# OmniMo

Install the local wheel, then run `omnimo demo` to make a portable motion viewer.
Everything runs offline. Open the printed HTML path in a browser.

```python
import omnimo as om
clip = om.load("my walk.bvh")
clip.preview()
```
