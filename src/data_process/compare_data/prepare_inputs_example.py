#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prepare_inputs_example.py

将你提供的两份原始 CSV 预处理为匹配脚本 time_caption_matcher.py 需要的统一字段：
- Meltwater -> 输出: mw_prepped.csv，包含:
    permalink, username, published_time, caption, Document ID(原样保留)
- MCL (Meta Content Library) -> 输出: mcl_prepped.csv，包含:
    created_time, username, caption_text, id(原样保留)

用法示例：
  python prepare_inputs_example.py \
    --meltwater raw_meltwater.csv \
    --mcl raw_mcl.csv \
    --out_meltwater mw_prepped.csv \
    --out_mcl mcl_prepped.csv \
    --mw_tz America/New_York

说明：
- Meltwater 原始列：Date, Time, URL, Author Handle, Title, Opening Text, Document ID
- MCL 原始列：creation_time, post_owner.username, text, id
- 如果 Meltwater 的 Date/Time 是本地时间且无时区，请使用 --mw_tz 指定，例如 America/New_York
"""

import argparse
import pandas as pd

def prep_meltwater(in_csv: str, out_csv: str, mw_tz: str | None) -> str:
    df = pd.read_csv(in_csv)

    # 1) 生成 published_time（把 Date + Time 合并）
    # 如果 Date/Time 无时区，使用 --mw_tz 本地化后再转 UTC；否则直接 to_datetime(..., utc=True)
    dt_str = (df.get('Date', '').astype(str).str.strip() + ' ' +
              df.get('Time', '').astype(str).str.strip()).str.strip()

    if mw_tz:
        # 先解析为“无时区的本地时间”，再本地化到 mw_tz，最后转 UTC
        t_local = pd.to_datetime(dt_str, errors='coerce')
        t_local = t_local.dt.tz_localize(mw_tz, nonexistent='NaT', ambiguous='NaT')
        df['published_time'] = t_local.dt.tz_convert('UTC')
    else:
        # 直接按 UTC 解析（如果源数据其实是本地时间，请优先使用 --mw_tz）
        df['published_time'] = pd.to_datetime(dt_str, errors='coerce', utc=True)

    # 2) 生成 username（优先用 Author Handle，去掉前导 @）
    if 'Author Handle' in df.columns:
        df['username'] = df['Author Handle'].astype(str).str.lstrip('@').str.strip()
    elif 'Author Name' in df.columns:
        df['username'] = df['Author Name'].astype(str).str.strip()
    else:
        df['username'] = ''

    # 3) 生成 caption（Title + Opening Text 合并）
    t1 = df.get('Title', '').fillna('').astype(str)
    t2 = df.get('Opening Text', '').fillna('').astype(str)
    df['caption'] = (t1 + ' ' + t2).str.strip()

    # 4) permalink（直接使用 URL）
    df['permalink'] = df.get('URL', '').astype(str)

    # 5) 导出需要字段（保留 Document ID 便于审计）
    keep = ['permalink', 'username', 'published_time', 'caption']
    if 'Document ID' in df.columns:
        keep.append('Document ID')
    df_out = df[keep].copy()
    df_out.to_csv(out_csv, index=False)
    return out_csv


def prep_mcl(in_csv: str, out_csv: str) -> str:
    df = pd.read_csv(in_csv)

    # 1) created_time（MCL 的 creation_time 通常是带时区的 ISO 字符串；统一到 UTC）
    df['created_time'] = pd.to_datetime(df.get('creation_time', ''), errors='coerce', utc=True)

    # 2) username（post_owner.username）
    if 'post_owner.username' in df.columns:
        df['username'] = df['post_owner.username'].astype(str).str.strip()
    else:
        # 尝试其它常见列名
        for alt in ['post_owner.username'.replace('.', '_'), 'owner_username', 'username']:
            if alt in df.columns:
                df['username'] = df[alt].astype(str).str.strip()
                break
        else:
            df['username'] = ''

    # 3) caption_text（text）
    df['caption_text'] = df.get('text', '').astype(str)

    # 4) 导出需要字段（保留 id 便于审计）
    keep = ['created_time', 'username', 'caption_text']
    if 'id' in df.columns:
        keep.append('id')
    df_out = df[keep].copy()
    df_out.to_csv(out_csv, index=False)
    return out_csv


def main():
    ap = argparse.ArgumentParser(description="Preprocess Meltwater & MCL CSVs to unified schemas.")
    ap.add_argument("--meltwater", help="Path to raw Meltwater CSV")
    ap.add_argument("--mcl", help="Path to raw MCL CSV")
    ap.add_argument("--out_meltwater", default="mw_prepped.csv", help="Output path for prepped Meltwater CSV")
    ap.add_argument("--out_mcl", default="mcl_prepped.csv", help="Output path for prepped MCL CSV")
    ap.add_argument("--mw_tz", default="America/New_York",
                    help="Timezone for Meltwater Date+Time if naive (default America/New_York). "
                         "Set empty string '' if you want to treat Meltwater times as UTC.")
    args = ap.parse_args()

    if args.meltwater:
        tz = None if (args.mw_tz is None or args.mw_tz == '') else args.mw_tz
        p1 = prep_meltwater(args.meltwater, args.out_meltwater, tz)
        print("Meltwater prepped:", p1)

    if args.mcl:
        p2 = prep_mcl(args.mcl, args.out_mcl)
        print("MCL prepped:", p2)


if __name__ == "__main__":
    main()
