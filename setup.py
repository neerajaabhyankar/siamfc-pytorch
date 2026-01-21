from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="siamfc-pytorch",
    version="1.0.0",
    author="Huang Lianghua",
    author_email="",
    description="A clean PyTorch implementation of SiamFC tracker",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/neerajaabhyankar/siamfc-pytorch",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.6",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.6",
    install_requires=[
        "torch>=1.0.0",
        "torchvision",
        "numpy",
        "opencv-python",
        "got10k",
    ],
)
