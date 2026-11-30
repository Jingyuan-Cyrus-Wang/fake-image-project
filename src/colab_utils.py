"""Small helpers used only inside Colab notebooks."""
import os

# Colab Secret names we accept for the Kaggle API token (the project owner's secret is "Kaggle_API").
KAGGLE_SECRET_NAMES = ("Kaggle_API", "KAGGLE_API_TOKEN")


def setup_kaggle_token(names=KAGGLE_SECRET_NAMES):
    """Copy the Kaggle token from Colab Secrets to ~/.kaggle/access_token (mode 600).

    The token is never printed or returned.
    """
    from google.colab import userdata
    token = None
    for name in names:
        try:
            token = userdata.get(name)
        except Exception:  # secret missing or notebook access not granted
            continue
        if token:
            break
    if not token:
        raise RuntimeError(f"No Kaggle token found in Colab Secrets (tried {names}). "
                           "Add one via the key icon on the left and enable 'Notebook access'.")
    os.makedirs(os.path.expanduser("~/.kaggle"), exist_ok=True)
    path = os.path.expanduser("~/.kaggle/access_token")
    with open(path, "w") as f:
        f.write(token.strip())
    os.chmod(path, 0o600)
    print(f"Kaggle token written from Colab secret '{name}'")
