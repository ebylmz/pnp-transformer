from setuptools import setup, find_packages

setup(
    name="pnp_transformer",
    version="0.1.0",
    description="Zero-shot 6D pose estimation for unseen objects",
    author="Emirkan Burak Yilmaz",
    author_email="emirkan.b.yilmaz@gmail.com",
    python_requires=">=3.11",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "opencv-python",
        "scipy",
        "scikit-learn",
        "tqdm",
        "pyyaml",
        "matplotlib",
        "tensorboard",
        "trimesh",
        "pyrender",
        "open3d",
        "timm",
        "pycocotools",
        "transformers>=4.56.0,<5.0",
    ],
)
