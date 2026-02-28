#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
restore_locations.py

場所ディレクトリの復元処理を行うスクリプト。

目的:
 - MyDrive 上に散在する場所ディレクトリを探し、中の日時ディレクトリ/画像を
   wni_all_image_final/<場所>/<日時>/ へ統合移動する
 - 場所ディレクトリ名から (1) などの重複サフィックスを除去して場所名を抽出
 - 日時ディレクトリごとに画像の重複チェックを行い、重複なら削除、非重複なら移動
 - すべての画像が移動/削除されたら空の日時ディレクトリと場所ディレクトリを削除

使い方 (Colab):
  from google.colab import drive, auth
  auth.authenticate_user()
  drive.mount('/content/drive')
  !python restore_locations.py

設定はファイル上部の定数を編集、または環境変数で上書きできます。

注意: 実行は破壊的（削除／移動）なので実行前に確認を求めます。
"""
from __future__ import annotations
import os
import sys
import json
import time
import re
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Set

try:
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError
    import google.auth
    from google.auth.exceptions import RefreshError
    try:
        from google.oauth2.credentials import Credentials as OAuthCredentials
    except Exception:
        OAuthCredentials = None
    try:
        from google_auth_oauthlib.flow import InstalledAppFlow
    except Exception:
        InstalledAppFlow = None
except ImportError:
    print('[ERROR] google-api-python-client が見つかりません。Colab 上で pip install してください。')
    sys.exit(1)

# ========== Config ============
SCOPES = ['https://www.googleapis.com/auth/drive']
FOLDER_MIME = 'application/vnd.google-apps.folder'
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.gif', '.bmp'}
DATE_DIR_RE = re.compile(r'^20\d{2}-\d{2}-\d{2}$')

# wni_all_image_final のパス (統合先)
DEST_BASE = os.environ.get('DEST_BASE', '/content/drive/MyDrive/yano/wni_all_image_final')

# MyDrive のルート (場所ディレクトリ探索範囲)
MYDRIVE_ROOT = '/content/drive/MyDrive'

# 場所名リスト (livecam_details.csv の Location 列から抽出) - 合計507箇所
KNOWN_LOCATIONS: Set[str] = {
    'JR阪和線 堺市駅 上空',
    'あわすのスキー場',
    'かつらぎ町',
    'かほく市高松',
    'さいたま市南区内谷',
    'さいたま市浦和区（浦和駅上空）',
    'さいたま市見沼区見沼インター上空',
    'すさみ町',
    'つがる市富萢町（東向）',
    'つくばみらい市',
    'みずほ台中央公園(日の出方向)',
    '一関市南新町',
    '七尾市',
    '三島市谷田富士山カメラ',
    '三島郡出雲崎町別ヶ谷',
    '三朝町',
    '三豊市詫間町',
    '三豊市豊中町',
    '三重県三重郡菰野町小島',
    '三重県伊賀市',
    '三重県松阪市',
    '三重県津市',
    '三重県鈴鹿市',
    '上天草市松島町',
    '上川町',
    '上総湊港海浜公園',
    '上越市',
    '上越市@山沿い',
    '下関市綾羅木（南の空）',
    '下関市豊北町神田上',
    '中津川市 リニア岐阜県駅前',
    '中津川市（北側）',
    '久留米市田主丸町',
    '九重町',
    '二戸市上斗米',
    '五ヶ瀬町桑野内',
    '五島市福江地区',
    '五條市二見',
    '井原市美星町宇戸',
    '亘理郡山元町',
    '京都市北区紫野',
    '京都市右京区京北塔町',
    '京都府亀岡市',
    '京都府京都市右京区',
    '京都府八幡市',
    '京都府相楽郡精華町',
    '今治市内',
    '仙台市宮城野区',
    '仙台市愛子中央',
    '仙台市若林区古城',
    '仙台市青葉区',
    '伊万里市黒川町畑川内',
    '伊勢市北部',
    '伊勢市東大淀町',
    '伊勢市西南西方向の空',
    '会津美里町',
    '会津若松市',
    '佐久市より浅間山遠望',
    '佐伯市',
    '佐渡市東大通',
    '佐賀県東松浦郡玄海町諸浦',
    '佐賀県鳥栖市原町',
    '佐賀県鹿島市',
    '倉敷市倉敷駅周辺',
    '倉敷市沙美海岸',
    '倉敷市玉島柏島',
    '八幡平市安比高原',
    '八街ろ',
    '兵庫県神戸市兵庫区',
    '兵庫県神戸市東灘区',
    '兵庫県神戸市東灘区向洋町',
    '内郷御台境町六反田',
    '出雲市多久町',
    '出雲市白枝町壱町田',
    '函館市湯川地区',
    '別府市鶴見岳',
    '前橋市富士見町',
    '前橋市富士見町　赤城山方面',
    '加賀市（日本海側）',
    '北九州市門司区',
    '北広島町志路原',
    '北杜市須玉町二日市場',
    '北海道小樽市',
    '北海道有珠郡壮瞥町',
    '北海道登別市',
    '北海道福島町',
    '北海道空知郡中富良野町',
    '北海道茅部郡森町',
    '北海道野付郡別海町',
    '十日町市',
    '千歳市',
    '千葉市若葉区',
    '千葉市若葉区の南東方向カメラ',
    '千葉県安房郡鋸南町勝山',
    '千葉県白井市復',
    '千葉県香取市',
    '南丹市八木町神吉',
    '南丹市日吉町',
    '南伊豆町下賀茂',
    '南風原町津嘉山',
    '博多南駅北西方向(那珂川市)',
    '印南町',
    '印西市中央南',
    '古河市東山田',
    '可児郡御嵩町伏見',
    '各務原市那加門前町',
    '吉藏',
    '名古屋市中川区',
    '名古屋市港区港明',
    '名古屋市瑞穂区',
    '名古屋市西区児玉',
    '名古屋市覚王山',
    '和木町瀬田',
    '和歌山市',
    '和歌山県和歌山市',
    '和歌山県東牟婁郡那智勝浦町',
    '和歌山県橋本市 南の空',
    '和泉市いぶき野',
    '唐津市菜畑',
    '喜界町赤連',
    '四万十市',
    '四国中央市新宮町  西向き 正面は杉杉杉',
    '四日市市大矢知町',
    '国東市(東南東方向)',
    '国東市国東町',
    '土岐市泉町久尻',
    '土浦市中高津',
    '土浦市大和町',
    '坂井市',
    '坂東市',
    '埼玉県三郷市(中川堤防)',
    '埼玉県草加市南西方面',
    '境港市湊町',
    '多気郡大台町',
    '大仙市高関上郷',
    '大分市大在中央',
    '大分県中津市牛神から中津駅方面(西向)',
    '大分県東国東郡姫島村',
    '大分県玖珠郡九重町',
    '大分県由布市挾間町',
    '大和市中央',
    '大和郡山市横田町',
    '大垣市',
    '大山南壁（伯耆富士）',
    '大島郡和泊町',
    '大崎市古川',
    '大村市協和町',
    '大津市和邇南浜(蓬莱山眺望)',
    '大津市本丸町',
    '大津市瀬田山',
    '大津市石山寺',
    '大竹市黒川',
    '大豊町粟生',
    '大野市',
    '大間町',
    '大阪市北区中之島',
    '大阪市北区本庄西',
    '大阪市東淀川区',
    '大阪府大阪市港区夕凪周辺',
    '天童市',
    '奈良市南紀寺',
    '奈良市登美ヶ丘',
    '奈良市藤ノ木台',
    '奈良県五條市田園',
    '奈良県大和郡山市',
    '奈良県大和高田市',
    '奈良県奈良市丸山町',
    '奈良県桜井市',
    '姫路市',
    '宇和島市日振島',
    '宇多津町浜六番丁',
    '宇都宮市',
    '宇都宮市駒生',
    '安来市汐手が丘（米子水鳥公園方向）',
    '安芸太田町加計',
    '宜野湾市我如古',
    '宜野湾市（東北東）',
    '宮城県女川町',
    '宮城県柴田郡川崎町',
    '宮城県栗原市栗駒',
    '宮崎市 大淀川/市役所対岸',
    '宮崎市下北方町',
    '宮崎市淀川一丁目',
    '宮津市日置',
    '富士山カメラ函南',
    '富山IC付近南の空',
    '富山県中新川郡立山町',
    '富山県南砺市田屋',
    '富山県朝日町（朝日岳•白馬岳）',
    '富山県砺波市荒高屋',
    '富山県魚津市',
    '寝屋川市三井南町',
    '対馬市厳原町',
    '小丸山スキー場',
    '小松島市大林町 南東',
    '小松島市大林町 南西',
    '小松市今江町',
    '小笠原父島',
    '小豆島オリーブ公園付近',
    '尼崎市栗山ポンプ場',
    '尾花沢市行沢',
    '尾道市栗原町',
    '山の内町',
    '山北町役場',
    '山口県山口市大内',
    '山口県山口市平井',
    '山口県岩国市門前町',
    '山形市北町',
    '山形市西',
    '山形県山形市',
    '山形県山形市鈴川付近',
    '山形県酒田市',
    '山梨県上野原市',
    '山梨県大月市猿橋町',
    '山梨県甲斐市竜王地区',
    '山梨県都留市',
    '岐阜市岩滝（南方向）',
    '岐阜県郡上市石徹白',
    '岡山市内',
    '岡山市北区一宮',
    '岡山市北区下中野',
    '岡山県岡山市南区片岡',
    '岡山県美作市',
    '岡崎市 豊田東',
    '岩内郡共和町',
    '岩国市室の木町',
    '岩手県　宮古市',
    '岩手県宮古市沿岸',
    '岩手県釜石市野田町 野田西公園付近',
    '岩手郡雫石町',
    '岩槻区南平野',
    '岩見沢IC',
    '島原市有明町',
    '島根県邑智郡邑南町',
    '島根県鹿足郡津和野町池村',
    '川口市大字里',
    '川崎区殿町 羽田✈(15～18時)通過有',
    '川崎市多摩区西生田',
    '川越市藤原町',
    '帯広市内',
    '帯広市西25条',
    '常総市豊岡町',
    '平戸市田平町',
    '広島市安佐北区',
    '広島市安佐北区真亀',
    '広島市安佐南区山本5丁目',
    '広島市東区中山西',
    '広島市西区庚午南',
    '広島県呉市',
    '広島県庄原市高野町',
    '広島県廿日市市宮島口',
    '延岡市土々呂町霧島台',
    '延岡市若葉町　愛宕山',
    '彦根市宮田町',
    '御殿場市二枚橋　富士山LIVE',
    '徳山東スカイカメラ',
    '徳島市不動西町',
    '徳島市八多町',
    '徳島県三好市山城町寺野',
    '志布志市志布志町志布志',
    '愛媛県宇和島市',
    '愛媛県新居浜市',
    '愛媛県松山市',
    '愛知県名古屋市港区',
    '愛知県稲沢市',
    '愛知県豊橋市(南西方向)',
    '愛知県豊田市',
    '所沢市中心部',
    '敦賀市内',
    '文京区本駒込②(東南東正面)',
    '斜里郡斜里町',
    '新ひだか町 静内',
    '新ひだか町静内旭町',
    '新潟市中央区上近江（南の空）',
    '新潟県上越市端っこ',
    '日南市下方',
    '日向市向江町(細島方向)',
    '日立市池の川さくらアリーナ付近',
    '旭川北東の空',
    '旭川市南方向',
    '明治神宮',
    '春日井市内',
    '昭和町',
    '朝倉郡筑前町',
    '木曽郡木曽町新開',
    '本宮市',
    '札幌IC',
    '札幌市西区（手稲山を山の手から）',
    '村山市楯岡',
    '東かがわ市',
    '東久留米市弥生(花小金井駅方面)',
    '東京都台東区寿',
    '東京都墨田区東部エリア',
    '東京都港区',
    '東京都荒川区',
    '東京都調布市',
    '東区箱崎',
    '東大阪市　国道308号暗峠',
    '東滝',
    '松山市',
    '松山市西垣生町',
    '松本市入山辺',
    '松柏',
    '松浦市志佐町白浜免',
    '柳津町細八',
    '栃木市木野地町',
    '栃木県宇都宮市',
    '栃木県宇都宮市江曽島町',
    '栃木県那須塩原市(南南東方向)',
    '栃木県那須塩原市(福島県方面)',
    '栃木県那須塩原市（日の出：南側）',
    '梼原町四万川',
    '棚倉町天王内',
    '横手市天下森スキー場',
    '横須賀市津久井浜',
    '横須賀市秋谷',
    '橋本市内',
    '橋本市紀見ケ丘',
    '武蔵野市',
    '比布町北',
    '水戸市内原１丁目(内原駅付近)',
    '氷川町網道',
    '氷見市内',
    '江戸川区篠崎町',
    '沖縄市明道',
    '沖縄県うるま市赤道',
    '沖縄自動車道 幸地IC (工事中)',
    '河東郡上士幌町東3線',
    '河東郡音更町宝来仲町南',
    '沼田市',
    '津山市上河原',
    '津市安濃町',
    '津市芸濃町',
    '浜松市中央区呉松町',
    '浦河郡浦河町',
    '淀川区西中島',
    '渋川市中郷',
    '滋賀県守山市',
    '滋賀県栗東市',
    '滋賀県近江八幡市鷹飼町',
    '潟上市',
    '熊本市南区',
    '熊本市東区江津',
    '熊本市西区二本木',
    '熊本県八代市',
    '熊本県熊本市東区若葉',
    '熊本県荒尾市川登',
    '爺ガ岳スキー場 エコーゲレンデ',
    '玉名郡和水町竈門',
    '田辺市',
    '由利本荘市  甑山',
    '甲府市富士見大橋',
    '男鹿市船川港',
    '留萌市港町#1',
    '登米市迫町森',
    '白山市（旧鶴来町）',
    '白石市白川犬卒都婆',
    '盛岡市東松園',
    '盛岡市高松',
    '相模原市中央区相模原駅前',
    '相馬市成田',
    '知多郡東浦町生路',
    '石垣市新川',
    '石狩市厚田',
    '石狩市花川北',
    '神奈川県川崎市高津区',
    '神奈川県横須賀市',
    '神戸市中央区',
    '神戸市垂水区舞多聞',
    '神戸市垂水区高丸',
    '神戸市東灘区',
    '神戸市灘区',
    '福井県勝山市(勝山市役所付近)',
    '福井県坂井市(東の空)',
    '福井県坂井市(西の空)',
    '福井県小浜市',
    '福井県福井市福井運動公園',
    '福井駅',
    '福岡市博多区空港前',
    '福岡市東区松香台',
    '福岡市西区元浜',
    '福岡県北九州市',
    '福島市蓬莱町',
    '福島市黒岩字弥生',
    '福島県いわき市',
    '福島県東白川郡矢祭町',
    '福津市津屋崎',
    '秋田市',
    '秋田県仙北市',
    '秋田県横手市',
    '秋田県秋田市',
    '稲毛海岸から東京湾を望む',
    '立山町',
    '笛吹市',
    '笛吹市春日居町',
    '笛吹市石和町',
    '筑西市小川',
    '箕面市彩都粟生南',
    '米子市',
    '米子市淀江町',
    '紫波郡矢巾町白沢',
    '綾部市',
    '緑区三室 見沼代用水 桜並木',
    '練馬区富士見台の富士山方面 夕焼けカメラ',
    '群馬県伊勢崎市稲荷町',
    '群馬県渋川市赤城町南部 標高340m付近',
    '群馬県高崎市',
    '群馬県高崎市栄町',
    '能美市',
    '舞鶴市　西港',
    '船橋市栄町1丁目',
    '芥見',
    '芦屋市',
    '花巻市石鳥谷町',
    '苫小牧市山手町',
    '茨城県坂東市',
    '草津市南山田町',
    '草津市南草津',
    '萩市大井',
    '薩摩川内市中郷',
    '虻田郡倶知安町',
    '虻田郡喜茂別町',
    '西伯郡南部町原',
    '西村山郡 大江町',
    '西条市壬生川',
    '西蒲区から弥彦山',
    '豊岡市',
    '越前市塚原町',
    '越前市定友町',
    '輪島市町野町',
    '遊佐町鳥海山',
    '那須塩原市',
    '那須郡那須町伊王野',
    '都城市',
    '都城市松元町',
    '都島区友渕町',
    '里見が丘',
    '野々市市',
    '金沢市粟崎町',
    '金沢市諸江町から西方向',
    '金沢市駅西新町',
    '金沢東IC近く医王山方向',
    '釧路市',
    '鎌ケ谷市東道野辺',
    '鎌倉市長谷（由比ガ浜・坂ノ下海岸）',
    '長岡市村田',
    '長崎市かき道（かきどう）',
    '長崎市の風頭(かざがしら)公園 周辺',
    '長崎市小峰町',
    '長崎市西海町',
    '長柄町',
    '長浜市大寺町',
    '長野市',
    '長野県上田市真田町',
    '長野県松川町',
    '関ケ原町',
    '防府市',
    '阿蘇郡南阿蘇村',
    '雲仙市国見町',
    '雲南市掛合町',
    '霧島市牧園町',
    '青森市',
    '青森市内（八甲田山）',
    '青森県八戸市鮫町',
    '青森県平川市',
    '青森県階上町',
    '静岡市葵区富厚里',
    '静岡県御前崎市',
    '静岡県磐田市向笠',
    '鞍岡丁子',
    '飯綱町',
    '香川県さぬき市長尾東',
    '香川県高松市三条町',
    '香椎浜',
    '高山市 高山市街',
    '高山市天性寺町・東山',
    '高岡市内',
    '高崎市下室田町',
    '高松市 鹿の井出水',
    '高松市多肥上町',
    '高松市松島町2丁目',
    '高松市（扇町）',
    '高松市（香西）',
    '高知市',
    '高知市万々',
    '高知市介良',
    '高知市介良乙',
    '高知市市街地',
    '高知県須崎市浦ノ内',
    '高知県香美市',
    '魚沼市',
    '魚津市内',
    '鳥取市袋川土手沿い',
    '鳥取県倉吉市',
    '鳥取県東伯郡琴浦町',
    '鳥取県西伯郡伯耆町',
    '鳥栖市元町',
    '鶴岡市',
    '鹿児島市唐湊',
    '鹿児島市星ケ峯　東',
    '鹿児島県姶良郡湧水町',
    '鹿児島県霧島市',
    '鹿角郡小坂町',
    '鹿部町',
    '黒尾峠',
    '黒部市',
    '龍郷町浦',
}

# 確認をスキップする場合は環境変数 PERFORM_ACTIONS=1 をセット
PERFORM_ACTIONS = os.environ.get('PERFORM_ACTIONS', '0') == '1'
# 処理上限 (0=無制限)
LIMIT = int(os.environ.get('LIMIT', '0'))
# 進捗表示頻度
PROGRESS_EVERY = int(os.environ.get('PROGRESS_EVERY', '5'))


def strip_location_suffix(name: str) -> str:
    """場所名から (1), (2) などの重複サフィックスを除去."""
    return re.sub(r'\s*\(\d+\)$', '', name)


def get_drive_credentials():
    """認証取得 (Colab 優先)."""
    in_colab = 'google.colab' in sys.modules
    if in_colab:
        try:
            from google.colab import auth as colab_auth
            colab_auth.authenticate_user()
            creds, _ = google.auth.default(scopes=SCOPES)
            if creds and creds.valid:
                print('[AUTH] colab default creds OK')
                return creds
        except Exception:
            pass
    try:
        creds, _ = google.auth.default(scopes=SCOPES)
        if creds and creds.valid:
            print('[AUTH] google.auth.default')
            return creds
        if creds and hasattr(creds, 'refresh'):
            creds.refresh(google.auth.transport.requests.Request())
            if creds.valid:
                return creds
    except Exception:
        pass
    print('[AUTH][ERROR] 認証に失敗しました')
    return None


class DriveHelper:
    def __init__(self, drive_service):
        self.drive = drive_service

    def api_call(self, func):
        res = func()
        if hasattr(res, 'execute'):
            return res.execute()
        return res

    def get_root_id(self) -> str:
        return self.api_call(lambda: self.drive.files().get(fileId='root', fields='id'))['id']

    def resolve_path_segment(self, parent_id: str, name: str) -> Optional[str]:
        esc = name.replace("'", "\\'")
        q = f"'{parent_id}' in parents and name = '{esc}' and mimeType = '{FOLDER_MIME}' and trashed = false"
        data = self.api_call(lambda: self.drive.files().list(q=q, spaces='drive', fields='files(id,name)', pageSize=10))
        files = data.get('files', [])
        return files[0]['id'] if files else None

    def search_folders_by_name(self, name: str) -> List[Dict[str, Any]]:
        """全 Drive から指定名のフォルダを検索 (trashed=false)."""
        esc = name.replace("'", "\\'")
        q = f"name = '{esc}' and mimeType = '{FOLDER_MIME}' and trashed = false"
        try:
            data = self.api_call(lambda: self.drive.files().list(
                q=q, spaces='drive', fields='files(id,name,parents)', pageSize=100,
                includeItemsFromAllDrives=True, supportsAllDrives=True))
            return data.get('files', [])
        except Exception as e:
            print(f'[WARN] search failed for name={name}: {e}')
            return []

    def list_children(self, parent_id: str, mime_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """親フォルダ直下の子アイテムを列挙."""
        q = f"'{parent_id}' in parents and trashed = false"
        if mime_type:
            q += f" and mimeType = '{mime_type}'"
        data = self.api_call(lambda: self.drive.files().list(q=q, spaces='drive', fields='files(id,name,mimeType)', pageSize=1000))
        return data.get('files', [])

    def list_files_in_folder(self, folder_id: str) -> List[Dict[str, Any]]:
        """フォルダ内のファイル (非フォルダ) を列挙."""
        q = f"'{folder_id}' in parents and mimeType != '{FOLDER_MIME}' and trashed = false"
        data = self.api_call(lambda: self.drive.files().list(q=q, spaces='drive', fields='files(id,name)', pageSize=1000))
        return data.get('files', [])

    def create_folder(self, name: str, parent_id: str) -> str:
        """フォルダ作成."""
        body = {'name': name, 'mimeType': FOLDER_MIME, 'parents': [parent_id]}
        created = self.api_call(lambda: self.drive.files().create(body=body, fields='id,name'))
        return created['id']

    def move_item(self, file_id: str, dest_parent_id: str) -> bool:
        """アイテムを別の親フォルダへ移動."""
        meta = self.api_call(lambda: self.drive.files().get(fileId=file_id, fields='id,parents'))
        prev_parents = ','.join(meta.get('parents', []))
        self.api_call(lambda: self.drive.files().update(fileId=file_id, addParents=dest_parent_id, removeParents=prev_parents, fields='id,parents'))
        return True

    def delete_item(self, file_id: str) -> bool:
        """アイテムを削除 (ゴミ箱へ)."""
        self.api_call(lambda: self.drive.files().update(fileId=file_id, body={'trashed': True}))
        return True

    def get_file_metadata(self, file_id: str) -> Dict[str, Any]:
        """ファイルのメタデータ取得."""
        return self.api_call(lambda: self.drive.files().get(fileId=file_id, fields='id,name,mimeType,trashed,parents'))


def is_image_file(name: str) -> bool:
    ext = os.path.splitext(name.lower())[1]
    return ext in IMAGE_EXTS


def is_date_folder(name: str) -> bool:
    return DATE_DIR_RE.match(name) is not None


@dataclass
class LocationFolder:
    folder_id: str
    folder_name: str
    location_name: str


def list_all_folders(helper: DriveHelper) -> List[Dict[str, Any]]:
    """MyDrive 内の全フォルダを一括取得 (ページング対応)."""
    print('[INFO] listing all folders in My Drive...')
    all_folders = []
    page_token = None
    
    while True:
        try:
            query = f"mimeType = '{FOLDER_MIME}' and trashed = false"
            params = {
                'q': query,
                'spaces': 'drive',
                'fields': 'nextPageToken, files(id, name, parents)',
                'pageSize': 1000,
                'includeItemsFromAllDrives': True,
                'supportsAllDrives': True,
            }
            if page_token:
                params['pageToken'] = page_token
            
            response = helper.api_call(lambda: helper.drive.files().list(**params))
            files = response.get('files', [])
            all_folders.extend(files)
            
            page_token = response.get('nextPageToken')
            if not page_token:
                break
                
        except Exception as e:
            print(f'[ERROR] listing folders: {e}')
            break
    
    print(f'[INFO] found {len(all_folders)} folders in total')
    return all_folders


def find_location_folders_in_mydrive_root(helper: DriveHelper, known_locs: Set[str]) -> List[LocationFolder]:
    """MyDrive直下のみから既知の場所名 (または (1) 付き) に該当するフォルダを探す."""
    # ルートIDを取得
    root_id = helper.get_root_id()

    # MyDrive直下のフォルダを列挙
    try:
        root_children = helper.list_children(root_id, mime_type=FOLDER_MIME)
    except Exception as e:
        print(f'[ERROR] failed to list MyDrive root children: {e}')
        return []

    # 場所名のバリエーションセット
    location_patterns = set()
    for loc in known_locs:
        location_patterns.add(loc)
        for i in range(1, 20):  # 最大 (19) まで
            location_patterns.add(f"{loc} ({i})")

    results: List[LocationFolder] = []
    for item in root_children:
        name = item.get('name', '')
        if name in location_patterns:
            base_name = strip_location_suffix(name)
            if base_name in known_locs:
                results.append(LocationFolder(
                    folder_id=item['id'],
                    folder_name=name,
                    location_name=base_name
                ))

    print(f'[INFO] found {len(results)} location folders in MyDrive root')
    return results


def resolve_dest_base_id(helper: DriveHelper, dest_path: str) -> Optional[str]:
    """dest_path を ID 解決."""
    if not dest_path.startswith('/content/drive/MyDrive'):
        print(f'[ERROR] dest_path must start with /content/drive/MyDrive: {dest_path}')
        return None
    rel = dest_path.split('/content/drive/MyDrive/')[1].split('/')
    current_id = helper.get_root_id()
    for seg in rel:
        if not seg:
            continue
        cid = helper.resolve_path_segment(current_id, seg)
        if not cid:
            # fallback: global search
            esc = seg.replace("'", "\\'")
            try:
                data = helper.api_call(lambda: helper.drive.files().list(
                    q=f"name = '{esc}' and trashed=false and mimeType='{FOLDER_MIME}'",
                    fields="files(id,name)",
                    includeItemsFromAllDrives=True, supportsAllDrives=True, pageSize=10))
                cands = data.get('files', [])
                if cands:
                    cid = cands[0]['id']
                    print(f'[FALLBACK] resolved {seg} -> {cid}')
            except Exception as e:
                print(f'[FALLBACK-ERROR] {seg}: {e}')
        if not cid:
            print(f'[ERROR] path segment not found: {seg}')
            return None
        current_id = cid
    return current_id


def process_location_folder(helper: DriveHelper, loc_folder: LocationFolder, dest_base_id: str, report: List[Dict]) -> int:
    """1つの場所フォルダを処理."""
    loc_name = loc_folder.location_name
    fid = loc_folder.folder_id
    fname = loc_folder.folder_name

    # 1. 場所フォルダ配下の日時ディレクトリを列挙
    try:
        children = helper.list_children(fid)
    except HttpError as e:
        print(f"[WARN] cannot list children for folder '{fname}' ({fid}): {e}")
        report.append({'location': loc_name, 'folder_id': fid, 'folder_name': fname, 'action': 'skip_insufficient_permissions'})
        return 0
    date_dirs = [c for c in children if c.get('mimeType') == FOLDER_MIME and is_date_folder(c['name'])]
    if not date_dirs:
        print(f'[INFO] no date dirs in location folder: {fname}')
        # 空なら場所フォルダ自体を削除
        try:
            helper.delete_item(fid)
        except HttpError as e:
            print(f"[WARN] cannot delete empty location folder '{fname}' ({fid}): {e}")
            report.append({'location': loc_name, 'folder_id': fid, 'folder_name': fname, 'action': 'skip_delete_insufficient_permissions'})
            return 0
        report.append({'location': loc_name, 'folder_id': fid, 'folder_name': fname, 'action': 'deleted_empty_location'})
        return 0

    # 2. 統合先の場所フォルダ (dest_base/<location>) を取得 or 作成
    dest_loc_id = helper.resolve_path_segment(dest_base_id, loc_name)
    if not dest_loc_id:
        print(f'[INFO] creating location folder in dest: {loc_name}')
        try:
            dest_loc_id = helper.create_folder(loc_name, dest_base_id)
        except HttpError as e:
            print(f"[WARN] cannot create destination location folder '{loc_name}': {e}")
            report.append({'location': loc_name, 'folder_id': fid, 'folder_name': fname, 'action': 'skip_create_dest_insufficient_permissions'})
            return 0

    moved_count = 0
    for date_dir in date_dirs:
        date_name = date_dir['name']
        date_id = date_dir['id']
        # 3. 日時ディレクトリ内の画像を列挙
        try:
            files = helper.list_files_in_folder(date_id)
        except HttpError as e:
            print(f"[WARN] cannot list files in date dir '{date_name}' ({date_id}): {e}")
            report.append({'location': loc_name, 'date_dir': date_name, 'date_id': date_id, 'action': 'skip_list_files_insufficient_permissions'})
            continue
        images = [f for f in files if is_image_file(f['name'])]
        if not images:
            # 画像がないので日時ディレクトリを削除
            try:
                helper.delete_item(date_id)
            except HttpError as e:
                print(f"[WARN] cannot delete empty date dir '{date_name}' ({date_id}): {e}")
                report.append({'location': loc_name, 'date_dir': date_name, 'date_id': date_id, 'action': 'skip_delete_date_insufficient_permissions'})
                continue
            report.append({'location': loc_name, 'folder_id': fid, 'date_dir': date_name, 'action': 'deleted_empty_date_dir'})
            continue

        # 4. 統合先に同じ日時ディレクトリがあるか確認
        dest_date_id = helper.resolve_path_segment(dest_loc_id, date_name)
        if not dest_date_id:
            # ない → 日時ディレクトリごと移動
            try:
                helper.move_item(date_id, dest_loc_id)
            except HttpError as e:
                print(f"[WARN] cannot move date dir '{date_name}' ({date_id}) to dest: {e}")
                report.append({'location': loc_name, 'date_dir': date_name, 'date_id': date_id, 'action': 'skip_move_date_insufficient_permissions'})
                continue
            report.append({'location': loc_name, 'folder_id': fid, 'date_dir': date_name, 'action': 'moved_whole_date_dir', 'image_count': len(images)})
            moved_count += len(images)
        else:
            # ある → 画像ごとに重複チェック
            try:
                dest_files = helper.list_files_in_folder(dest_date_id)
            except HttpError as e:
                print(f"[WARN] cannot list dest files in '{date_name}' ({dest_date_id}): {e}")
                report.append({'location': loc_name, 'date_dir': date_name, 'dest_date_id': dest_date_id, 'action': 'skip_list_dest_files_insufficient_permissions'})
                dest_files = []
            dest_names = {f['name'] for f in dest_files}
            for img in images:
                img_name = img['name']
                img_id = img['id']
                if img_name in dest_names:
                    # 重複 → 削除
                    try:
                        helper.delete_item(img_id)
                    except HttpError as e:
                        print(f"[WARN] cannot delete duplicate image '{img_name}' ({img_id}): {e}")
                        report.append({'location': loc_name, 'date_dir': date_name, 'image': img_name, 'image_id': img_id, 'action': 'skip_delete_image_insufficient_permissions'})
                        continue
                    report.append({'location': loc_name, 'date_dir': date_name, 'image': img_name, 'action': 'deleted_duplicate'})
                else:
                    # 非重複 → 移動
                    try:
                        helper.move_item(img_id, dest_date_id)
                    except HttpError as e:
                        print(f"[WARN] cannot move image '{img_name}' ({img_id}) to dest: {e}")
                        report.append({'location': loc_name, 'date_dir': date_name, 'image': img_name, 'image_id': img_id, 'action': 'skip_move_image_insufficient_permissions'})
                        continue
                    report.append({'location': loc_name, 'date_dir': date_name, 'image': img_name, 'action': 'moved_image'})
                    moved_count += 1
            # すべての画像を処理したら日時ディレクトリを削除
            try:
                helper.delete_item(date_id)
            except HttpError as e:
                print(f"[WARN] cannot delete processed date dir '{date_name}' ({date_id}): {e}")
                report.append({'location': loc_name, 'date_dir': date_name, 'date_id': date_id, 'action': 'skip_delete_processed_date_insufficient_permissions'})
                # continue without deletion
            report.append({'location': loc_name, 'date_dir': date_name, 'action': 'deleted_processed_date_dir'})

    # 5. すべての日時ディレクトリを処理したら場所フォルダを削除
    try:
        helper.delete_item(fid)
    except HttpError as e:
        print(f"[WARN] cannot delete location folder after move '{fname}' ({fid}): {e}")
        report.append({'location': loc_name, 'folder_id': fid, 'folder_name': fname, 'action': 'skip_delete_location_after_move_insufficient_permissions', 'moved_images': moved_count})
        return moved_count
    report.append({'location': loc_name, 'folder_id': fid, 'folder_name': fname, 'action': 'deleted_location_after_move', 'moved_images': moved_count})
    return moved_count


def run():
    print('[START] restore_locations')
    if not os.path.exists('/content/drive/MyDrive'):
        print('[ERROR] /content/drive/MyDrive が存在しません。drive.mount を行ってください。')
        return

    if not KNOWN_LOCATIONS:
        print('[ERROR] KNOWN_LOCATIONS が空です。コード内に場所名リストを追加してください。')
        return

    creds = get_drive_credentials()
    if not creds:
        print('[ERROR] 認証に失敗しました')
        return
    drive_service = build('drive', 'v3', credentials=creds)
    helper = DriveHelper(drive_service)

    # 統合先 ID 解決
    dest_base_id = resolve_dest_base_id(helper, DEST_BASE)
    if not dest_base_id:
        return
    print(f'[INFO] DEST_BASE_ID={dest_base_id}')

    # 場所フォルダを検索（MyDrive直下のみ）
    print('[INFO] searching for location folders in MyDrive root...')
    loc_folders = find_location_folders_in_mydrive_root(helper, KNOWN_LOCATIONS)
    print(f'[INFO] found {len(loc_folders)} location folders in MyDrive root')

    if not loc_folders:
        print('[WARN] 対象フォルダ無し')
        return

    # 確認
    if not PERFORM_ACTIONS:
        ans = input(f'{len(loc_folders)} 個の場所フォルダを処理します。実行しますか？(y/N) -> ').strip().lower()
        if ans != 'y':
            print('中止しました')
            return

    # 処理
    ts = time.strftime('%Y%m%d_%H%M%S')
    out_dir = os.path.join(MYDRIVE_ROOT, f'restore_locations_run_{ts}')
    os.makedirs(out_dir, exist_ok=True)
    report = []

    total = len(loc_folders)
    if LIMIT and LIMIT > 0:
        total = min(total, LIMIT)
        loc_folders = loc_folders[:total]
    print(f'[INFO] processing total={total}')
    sys.stdout.flush()

    total_moved = 0
    for idx, loc_fld in enumerate(loc_folders, start=1):
        moved = process_location_folder(helper, loc_fld, dest_base_id, report)
        total_moved += moved
        if idx % PROGRESS_EVERY == 0 or idx == total:
            print(f'[PROGRESS] {idx}/{total} processed, total_moved={total_moved}')
            sys.stdout.flush()

    # write final report
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'report.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print('[DONE] report written to', out_dir)
    print(f'[SUMMARY] total_moved_images={total_moved}')


if __name__ == '__main__':
    run()
