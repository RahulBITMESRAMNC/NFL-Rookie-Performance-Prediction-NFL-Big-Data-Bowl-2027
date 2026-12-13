import os
import shutil
import kagglehub

# Needs Kaggle credentials (kaggle.json in ~/.kaggle or KAGGLE_USERNAME / KAGGLE_KEY env vars)
# and you must click "Join Competition" + accept rules on the competition page first.
path = kagglehub.competition_download("nfl-big-data-bowl-2027")
print("Downloaded to:", path)

# Copy into local ./data so notebooks can use relative paths
os.makedirs("data", exist_ok=True)
for name in os.listdir(path):
    src = os.path.join(path, name)
    dst = os.path.join("data", name)
    if os.path.isdir(src):
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst)
print("Files in ./data:", os.listdir("data"))