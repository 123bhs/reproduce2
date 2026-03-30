import argparse
import time


def main() -> None:
    """
    不改训练代码的前提下，单独测量 LoadData.loadData 的耗时与输出形状。

    典型用法：
      python tools/measure_load_data.py --estimate_window 16 --predict_window 128 --down_rate 8 --train_samples 30000
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--estimate_window", type=int, default=16)
    parser.add_argument("--predict_window", type=int, default=128)
    parser.add_argument("--down_rate", type=int, default=8)
    parser.add_argument("--train_samples", type=int, default=30000)
    parser.add_argument("--features", type=int, default=4, help="温度输出维度（用于推断 control_dim）")
    args = parser.parse_args()

    windows = args.estimate_window + args.predict_window

    t0 = time.perf_counter()
    try:
        import LoadData as ld
    except Exception as e:
        raise SystemExit(f"导入 LoadData 失败：{e!r}")

    t1 = time.perf_counter()
    train, valid, test = ld.loadData(windows=windows, samples=args.train_samples, down=args.down_rate)
    t2 = time.perf_counter()

    print("import_LoadData_sec:", round(t1 - t0, 3))
    print("loadData_sec:", round(t2 - t1, 3))
    print("shapes:")
    print("  train:", getattr(train, "shape", None))
    print("  valid:", getattr(valid, "shape", None))
    print("  test: ", getattr(test, "shape", None))

    try:
        control_dim = int(train.shape[-1] - args.features)
        print("inferred_control_dim:", control_dim)
    except Exception:
        pass


if __name__ == "__main__":
    main()

