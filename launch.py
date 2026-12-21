from modules import launch_utils
list_extensions = launch_utils.list_extensions
args = launch_utils.args
run_pip = launch_utils.run_pip
is_installed = launch_utils.is_installed
run_extension_installer = launch_utils.run_extension_installer


def main():
    if launch_utils.args.dump_sysinfo:
        filename = launch_utils.dump_sysinfo()

        print(f"Sysinfo saved as {filename}. Exiting...")

        exit(0)

    launch_utils.startup_timer.record("initial startup")

    with launch_utils.startup_timer.subcategory("prepare environment"):
        if not launch_utils.args.skip_prepare_environment:
            launch_utils.prepare_environment()

    if launch_utils.args.forge_ref_a1111_home:
        launch_utils.configure_forge_reference_checkout(launch_utils.args.forge_ref_a1111_home)


    #### gradio fixes
    from pathlib import Path
    import os
    import shutil

    venv_dir = os.environ.get("VENV_DIR", "") if not os.environ.get("SKIP_VENV", 0) else None
    if venv_dir:
        venv_dir = Path(venv_dir)
    if venv_dir is None or not venv_dir.exists():
        venv_dir = Path(__file__).resolve().parent.parent / "system"
    venv_gradio = venv_dir / "python/Lib/site-packages/gradio"
    fix_root = Path(__file__).resolve().parent / "packages/_gradio_fixes"

    version_file = venv_gradio / "package.json"
    if version_file.exists():
        with open(version_file, "r") as version:
            if '"version": "4.40.0"' in version.read():
                for patch_file in fix_root.rglob("*"):
                    if not patch_file.is_file():
                        continue

                    rel = patch_file.relative_to(fix_root)
                    target = venv_gradio / rel

                    if target.exists():
                        if target.stat().st_mtime != patch_file.stat().st_mtime: # basic filetime modified check
                            print(f"[GradioFix] Patching venv Gradio {rel}")
                            backup_name = f"{target.stem}{target.suffix}_original"
                            backup = target.with_name(backup_name)
                            if not backup.exists():
                                shutil.copy2(target, target.with_name(backup_name))
                            shutil.copy2(patch_file, target)
                    else:
                        print(f"[GradioFix] Not found {rel}")
            else:
                print("[GradioFix] Not patching: Gradio version mismatch")
    else:
        print("[GradioFix] Not patching: could not determine Gradio version")

    launch_utils.start()


if __name__ == "__main__":
    main()
