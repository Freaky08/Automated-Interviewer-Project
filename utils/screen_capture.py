import pyautogui
import time
import os
from datetime import datetime

def capture_screen_with_delay(delay=5):
    time.sleep(delay)

    os.makedirs("screens", exist_ok=True)
    filename = f"screens/project_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"

    screenshot = pyautogui.screenshot()
    screenshot.save(filename)

    return filename
