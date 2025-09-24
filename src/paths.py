import pathlib, os

def base_dir():
    # If running from Streamlit or CLI, this finds repo root (contains /src/)
    here = pathlib.Path(__file__).resolve()
    for _ in range(6):
        if (here / "src").exists() or (here / "app.py").exists():
            return here
        here = here.parent
    return pathlib.Path(os.getcwd())

def p_artifacts():
    return base_dir() / "artifacts"

def p_news():
    return base_dir() / "news"

def p_models():
    return base_dir() / "models"

def p_data():
    return base_dir() / "data"

def p_decisions():
    return p_artifacts() / "decisions"