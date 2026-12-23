import argparse
import sqlite3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="outputs/reports/inspections.db")
    parser.add_argument("--id", type=int, required=True)
    parser.add_argument(
        "--status",
        choices=["APPROVED_DEFECT", "FALSE_POSITIVE", "PASS_CONFIRMED"],
        required=True,
    )
    args = parser.parse_args()

    conn = sqlite3.connect(args.db)
    conn.execute("UPDATE inspections SET reviewer_status = ? WHERE id = ?", (args.status, args.id))
    conn.commit()
    row = conn.execute(
        "SELECT id, image_name, triage_bucket, reviewer_status FROM inspections WHERE id = ?",
        (args.id,),
    ).fetchone()
    conn.close()
    print("Updated:", row)


if __name__ == "__main__":
    main()