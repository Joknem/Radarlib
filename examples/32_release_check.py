"""核对候选包身份、源码覆盖和文档链接，并可在仓库外重建两个源码包。

结果仅证明列出的包检查，不代替产品流程、跨平台 CI 或设备验收。
重建过程由 uv 管理，临时目录在成功或失败时都清理。
"""

import argparse
import hashlib
import json
import re
import subprocess
import tarfile
import tempfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path
from urllib.parse import unquote


def digest(data):
    """计算实际字节摘要，避免以文件名或修改时间代替身份。"""
    return hashlib.sha256(data).hexdigest()


def source_files(root):
    """枚举交付所需源码；不依赖尚未提交文件的 Git 状态。"""
    names = {
        "pyproject.toml",
        "uv.lock",
        "Cargo.toml",
        "Cargo.lock",
        ".python-version",
        "MANIFEST.in",
        "README.md",
        "CHANGELOG.md",
        "RadarForge_ROADMAP.md",
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
        "crates/radarforge-core/LICENSE",
        "crates/radarforge-py/LICENSE",
    }
    for folder, suffixes in {
        "python/radarforge": {".py", ".html", ".js", ".css", ".npz", ".txt"},
        "docs": {".md"},
        "examples": {".py", ".toml"},
        "tests": {".py"},
        "crates": {".toml", ".rs"},
        ".github/workflows": {".yml"},
    }.items():
        for path in (root / folder).rglob("*"):
            if path.is_file() and path.suffix in suffixes and "target" not in path.parts:
                names.add(path.relative_to(root).as_posix())
    return {name: (root / name).read_bytes() for name in sorted(names)}


def wheel_contents(path, package, version):
    """检查分发元数据，返回实际包负载；不同平台原生二进制不作字节等同承诺。"""
    with zipfile.ZipFile(path) as archive:
        metadata = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
        if len(metadata) != 1:
            raise ValueError(f"{path.name} 缺少唯一包元数据")
        meta = BytesParser().parsebytes(archive.read(metadata[0]))
        if meta["Name"].replace("_", "-") != package or meta["Version"] != version:
            raise ValueError(f"{path.name} 的内部包名/版本与候选不一致")
        if meta["License-Expression"] != "MIT":
            raise ValueError(f"{path.name} 未声明 MIT 许可证")
        license_files = meta.get_all("License-File", [])
        if "LICENSE" not in license_files:
            raise ValueError(f"{path.name} 缺少根许可证")
        dist_info = metadata[0].rsplit("/", 1)[0]
        for name in license_files:
            if f"{dist_info}/licenses/{name}" not in archive.namelist():
                raise ValueError(f"{path.name} 缺少声明的许可证文件 {name}")
        if set(meta.get("Requires-Python", "").replace(" ", "").split(",")) != {">=3.11", "<3.14"}:
            raise ValueError("包的 Python 支持范围与验收矩阵不一致")
        if package == "radarforge":
            requirements = meta.get_all("Requires-Dist", [])
            if not any(f"radarforge-native=={version}" in r for r in requirements):
                raise ValueError("核心 wheel 未固定对应原生候选版本")
        payload = {
            n: archive.read(n)
            for n in archive.namelist()
            if not n.endswith("/") and ".dist-info/" not in n
        }
    return payload


def check_links(root, files):
    """检查文档的本地文件链接；章节语义仍需人工复核。"""
    count = 0
    for name, data in files.items():
        if not name.endswith(".md"):
            continue
        for target in re.findall(r"\]\(([^)]+)\)", data.decode("utf-8")):
            target = unquote(target.strip("<>").split("#", 1)[0])
            if not target or "://" in target or target.startswith("mailto:"):
                continue
            if not (root / name).parent.joinpath(target).exists():
                raise ValueError(f"文档链接失效：{name} → {target}")
            count += 1
    return count


def check_release(root, packages, rebuild):
    """核对最终候选四个分发文件，返回证据；任何不一致使检查失败。"""
    files = source_files(root)
    version = tomllib.loads(files["pyproject.toml"].decode())["project"]["version"]
    cargo_version = re.sub(r"rc(\d+)$", r"-rc.\1", version)
    for file in ("crates/radarforge-core/Cargo.toml", "crates/radarforge-py/Cargo.toml"):
        if tomllib.loads(files[file].decode())["package"]["version"] != cargo_version:
            raise ValueError(f"{file} 版本不匹配")
    native_project = tomllib.loads(files["crates/radarforge-py/pyproject.toml"].decode())
    if native_project["project"]["version"] != version:
        raise ValueError("原生 Python 包版本不匹配")
    for lock, names, expected in (
        ("uv.lock", {"radarforge", "radarforge-native"}, version),
        ("Cargo.lock", {"radarforge-core", "radarforge-py"}, cargo_version),
    ):
        entries = tomllib.loads(files[lock].decode())["package"]
        actual = {p["name"]: p["version"] for p in entries if p["name"] in names}
        if actual != dict.fromkeys(names, expected):
            raise ValueError(f"{lock} 未锁定当前候选")
    core = packages / f"radarforge-{version}-py3-none-any.whl"
    natives = list(packages.glob(f"radarforge_native-{version}-*.whl"))
    if len(natives) != 1:
        raise ValueError("请在当前构建目录提供唯一的本平台原生 wheel")
    native = natives[0]
    distributions = [core, native] + [
        packages / f"{name}-{version}.tar.gz" for name in ("radarforge", "radarforge_native")
    ]
    payload = wheel_contents(core, "radarforge", version)
    expected = {n.removeprefix("python/"): b for n, b in files.items() if n.startswith("python/")}
    if payload != expected:
        raise ValueError("核心 wheel 的 Python、界面或船舶数据与当前源码不完全相同")
    wheel_contents(native, "radarforge-native", version)
    with zipfile.ZipFile(core) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
        # Python 分发元数据正文按 UTF-8 编码；邮件解析器默认 ASCII 会损坏中文。
        body = re.split(rb"\r?\n\r?\n", archive.read(name), maxsplit=1)[1].decode("utf-8")
        if body.strip() != files["README.md"].decode("utf-8").strip():
            raise ValueError("核心包的 README 与当前交付说明不一致")
    with tarfile.open(distributions[2]) as archive:
        contents = {
            m.name.split("/", 1)[1]: archive.extractfile(m).read()
            for m in archive.getmembers()
            if m.isfile() and "/" in m.name
        }
    for name, data in files.items():
        if contents.get(name) != data:
            raise ValueError(f"核心源码包缺少或改变了 {name}")
    if any(set(Path(n).parts) & {"artifacts", "target", ".venv", "__pycache__"} for n in contents):
        raise ValueError("源码包混入实验、编译或环境缓存")
    with tarfile.open(distributions[3]) as archive:
        native_contents = {
            m.name.split("/", 1)[1]: archive.extractfile(m).read()
            for m in archive.getmembers()
            if m.isfile() and "/" in m.name
        }
    # maturin 会重写归档中的 manifest 路径；Rust 实现和锁文件必须原样交付。
    for name, data in files.items():
        if (name.startswith("crates/") and name.endswith(".rs")) or name == "Cargo.lock":
            if native_contents.get(name) != data:
                raise ValueError(f"原生源码包缺少或改变了 {name}")
    generators = {}
    for wheel in (core, native):
        with zipfile.ZipFile(wheel) as archive:
            name = next(n for n in archive.namelist() if n.endswith(".dist-info/WHEEL"))
            generators[wheel.name] = BytesParser().parsebytes(archive.read(name))["Generator"]
    report = {
        "scope": "本地候选构建身份与源码重建，不等同于稳定发布",
        "version": version,
        "source_sha256": {n: digest(b) for n, b in files.items()},
        "artifacts_sha256": {p.name: digest(p.read_bytes()) for p in distributions},
        "wheel_source_files_equal": len(expected),
        "sdist_source_files_equal": len(files),
        "local_document_links_checked": check_links(root, files),
        "build_generators": generators,
        "readme_metadata_equal": True,
        "native_sdist_rust_sources_equal": True,
        "rebuilds": [],
        "pending_release_gates": [
            "Linux/Windows 实际 CI 与最终包验收",
            "包索引分发尚未执行",
        ],
    }
    if rebuild:
        destination = packages / "rebuilt"
        destination.mkdir(exist_ok=True)
        for package, sdist in zip(
            ("radarforge", "radarforge-native"), distributions[2:], strict=True
        ):
            with tempfile.TemporaryDirectory(prefix="radarforge-sdist-") as directory:
                # cwd 在仓库外，uv 从归档构建；不能偷偷使用工作区缺失的文件。
                result = subprocess.run(
                    ["uv", "build", str(sdist), "--wheel", "--out-dir", str(destination)],
                    cwd=directory,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                (packages / f"rebuild-{package}.log").write_text(
                    result.stdout + result.stderr, encoding="utf-8"
                )
                if result.returncode:
                    raise RuntimeError(f"{package} 源码包重建失败，见构建日志")
            pattern = f"{package.replace('-', '_')}-{version}-*.whl"
            matches = list(destination.glob(pattern))
            if len(matches) != 1:
                raise ValueError("重建目录中当前版本 wheel 不唯一")
            rebuilt = matches[0]
            data = wheel_contents(rebuilt, package, version)
            if package == "radarforge" and data != payload:
                raise ValueError("源码包重建的核心负载与候选 wheel 不同")
            report["rebuilds"].append(
                {
                    "package": package,
                    "file": str(rebuilt),
                    "sha256": digest(rebuilt.read_bytes()),
                    "core_payload_equal": True if package == "radarforge" else None,
                }
            )
    return report


def draw_install_matrix(packages):
    """读取当前包的实际安装记录；缺失证据显示待验收，不以构建成功代替运行。"""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import ListedColormap

    from radarforge.plotting import _setup_font

    _setup_font()
    version = json.loads((packages / "release-check.json").read_text())["version"]
    versions = ("3.11", "3.12", "3.13")
    profiles = ("core", "ui", "native")
    matrix = np.zeros((3, 3), dtype=int)
    for filename in ("minimal-install-check.json", "install-check.json"):
        path = packages / filename
        if not path.exists():
            continue
        report = json.loads(path.read_text())
        if "wheel" in report:
            assert digest(Path(report["wheel"]).read_bytes()) == report["sha256"]
        else:
            assert all(
                digest((packages / n).read_bytes()) == h for n, h in report["wheels"].items()
            )
        for item in report["installs"]:
            assert item["package_version"] == version
            python = ".".join(item["python"].split(".")[:2])
            profile = item.get("profile", "native")
            if profile == "core":
                assert item["results"] and all(c["replay_equal"] for c in item["results"])
            elif profile == "ui":
                assert (
                    item["results"]["restart"]
                    and item["results"]["replay_and_algorithm_comparison"]
                )
            else:
                assert item["plugin_replay_equal"] and item["external_frontend_consumed"]
            matrix[profiles.index(profile), versions.index(python)] = 1
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.imshow(matrix, cmap=ListedColormap(["#e2e6eb", "#b8e0d2"]), vmin=0, vmax=1, aspect="auto")
    for row in range(3):
        for col in range(3):
            ax.text(col, row, "已通过" if matrix[row, col] else "待验收", ha="center", va="center")
    ax.set(
        xticks=range(3),
        xticklabels=versions,
        yticks=range(3),
        yticklabels=("纯核心", "本地 UI", "原生扩展"),
        xlabel="uv 管理的 Python 版本",
        title=f"RadarForge {version}｜本轮独立安装矩阵",
    )
    fig.text(0.5, 0.025, "本机记录；Linux / Windows 实际 CI 仍需独立证据", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(packages / "install-matrix.png", dpi=160)
    plt.close(fig)


def main():
    """命令行生成可追溯报告；每次根据当前文件重新检查。"""
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages-dir", type=Path, default=root / "artifacts/packages")
    parser.add_argument("--rebuild-sdists", action="store_true")
    parser.add_argument("--draw-install-matrix", action="store_true", help="需安装 viz 可选依赖")
    args = parser.parse_args()
    packages = args.packages_dir.resolve()
    report = check_release(root, packages, args.rebuild_sdists)
    output = packages / "release-check.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.draw_install_matrix:
        draw_install_matrix(packages)
    print(json.dumps({"version": report["version"], "report": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
