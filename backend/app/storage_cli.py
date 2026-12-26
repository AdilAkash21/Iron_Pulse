import argparse

from app.streaming_storage import create_database_backup, restore_database_backup


def main() -> None:
    parser = argparse.ArgumentParser(description="IronPulse SQLite backup utilities.")
    parser.add_argument("action", choices=("backup", "restore"))
    parser.add_argument("--from", dest="backup_path")
    parser.add_argument(
        "--confirm-restore",
        action="store_true",
        help="Required to replace the active database during restore.",
    )
    args = parser.parse_args()

    if args.action == "backup":
        backup = create_database_backup()
        print(f"Backup created: {backup}")
        return
    if not args.backup_path:
        parser.error("restore requires --from <backup-path>")
    if not args.confirm_restore:
        parser.error("restore requires --confirm-restore")

    restored = restore_database_backup(args.backup_path)
    print(f"Database restored from {args.backup_path} to {restored}")


if __name__ == "__main__":
    main()
