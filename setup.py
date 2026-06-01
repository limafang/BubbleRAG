from pathlib import Path
from setuptools import setup, find_packages


def read_readme() -> str:
    for name in ("README.md", "readme.md", "README.rst"):
        p = Path(__file__).parent / name
        if p.exists():
            return p.read_text(encoding="utf-8")
    return "BubbleRAG: graph RAG for black-box knowledge graphs"


setup(
    name="bubble-rag",
    version="0.1.0",
    author="",
    author_email="",
    description="BubbleRAG components and information extraction utilities",
    license="MIT",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="",
    packages=find_packages(),
    include_package_data=True,
    python_requires=">=3.9",
    install_requires=[
        "openai>=1.0.0",
        "numpy>=1.24",
        "networkx>=3.0",
        "pymilvus>=2.4",
        "tenacity>=8.0",
        "tqdm>=4.0",
        "ijson>=3.0",
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
    ],
)
