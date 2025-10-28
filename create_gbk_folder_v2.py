#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
正确创建GBK编码的"以往学期"文件夹
"""

import ftplib

host = '10.132.219.5'
port = 955

ftp = ftplib.FTP()
ftp.connect(host, port, timeout=30)
ftp.login()
# 关键：设置FTP编码为latin-1，这样mkd命令发送的字节就是我们想要的GBK字节
ftp.encoding = 'latin-1'

print(f"✅ 已连接到FTP服务器")
print(f"📝 FTP编码: {ftp.encoding}")

# 切换到testfolder
ftp.cwd('/testfolder')
print(f"✅ 已切换到/testfolder")

# 准备GBK编码的文件夹名
folder_name_utf8 = "以往学期"
folder_name_gbk_bytes = folder_name_utf8.encode('gbk')
# 将GBK字节转换为latin-1字符串（这样ftplib会原样发送这些字节）
folder_name_for_ftp = folder_name_gbk_bytes.decode('latin-1')

print(f"\n📝 文件夹名称（UTF-8）: {folder_name_utf8}")
print(f"📝 GBK编码字节: {folder_name_gbk_bytes}")
print(f"📝 用于FTP的字符串: {repr(folder_name_for_ftp)}")

# 先检查是否存在同名文件夹
print(f"\n🔍 检查是否已存在...")
lines = []
ftp.retrlines('LIST', lines.append)

found_gbk = False
for line in lines:
    try:
        raw_bytes = line.encode('latin-1')
        decoded = raw_bytes.decode('gbk', errors='ignore')
        if folder_name_utf8 in decoded and not ('_' in decoded or '\\' in decoded):
            print(f"⚠️  发现GBK编码的文件夹: {decoded}")
            found_gbk = True
    except:
        pass

if not found_gbk:
    print(f"\n📁 创建GBK编码的文件夹...")
    try:
        ftp.mkd(folder_name_for_ftp)
        print(f"✅ 成功创建文件夹")
    except Exception as e:
        print(f"❌ 创建失败: {e}")
else:
    print(f"\n✅ GBK编码的文件夹已存在")

# 验证
print(f"\n🔍 验证文件夹列表:")
lines = []
ftp.retrlines('LIST', lines.append)
for line in lines:
    try:
        raw_bytes = line.encode('latin-1')
        decoded = raw_bytes.decode('gbk', errors='ignore')
        if folder_name_utf8 in decoded:
            print(f"✅ {decoded}")
    except:
        pass

ftp.quit()
print(f"\n✅ 完成")
