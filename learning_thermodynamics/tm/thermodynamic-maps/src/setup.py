from setuptools import find_packages, setup

setup(
    name="thermodynamic-maps",
    version="0.2.0",
    description=(
        "Exponentially Tilted Thermodynamic Maps for generative modeling "
        "across thermodynamic conditions"
    ),
    url=(
        "https://github.com/azamat-rizuan/"
        "thermodynamic-maps-with_exp_tilting"
    ),
    packages=find_packages(),
    include_package_data=True,
    install_requires=[
        "einops",
        "numpy",
        "PyYAML",
        "torch>=2.3",
        "tqdm",
    ],
    extras_require={
        "dev": [
            "jupyter",
            "matplotlib",
            "scipy",
        ],
    },
    author="Azamat Rizuan, Lukas Herron",
    author_email=(
        "92893633+azamat-rizuan@users.noreply.github.com, "
        "lherron@umd.edu"
    ),
    python_requires=">=3.10",
)
