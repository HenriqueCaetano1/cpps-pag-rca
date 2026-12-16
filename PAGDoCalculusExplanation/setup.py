from pathlib import Path

from setuptools import setup


README = Path(__file__).with_name("README.md").read_text(encoding="utf-8")


setup(
    name="PAGDoCalculusExplanation",
    version="0.1.0",
    description="Tools for identification, evaluation and explanation of do-calculus effects on PAGs.",
    long_description=README,
    long_description_content_type="text/markdown",
    python_requires=">=3.10",
    packages=["PAGDoCalculusExplanation"],
    package_dir={"PAGDoCalculusExplanation": "."},
    install_requires=[
        "numpy>=1.24",
        "pandas>=2.0",
        "matplotlib>=3.7",
        "networkx>=3.0",
        "scipy>=1.10",
        "seaborn>=0.12",
        "pgmpy>=0.1.25",
        "causal-learn>=0.1.3.8",
        "psutil>=5.9",
        "pygraphviz>=1.11",
        "pydot>=1.4",
    ],
    include_package_data=True,
)
