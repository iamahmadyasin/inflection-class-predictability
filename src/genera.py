# Title: Genera and families
# Description: Genus and family of every language, and the lists of excluded and
#   generated tables. Imported by the analysis scripts.
# Inputs: None
# Outputs: None
# Dependencies: Python 3
# Author: Ahmad Yasin
# License: MIT

GENUS = {
    "dan": "Germanic",
    "deu": "Germanic",
    "eng": "Germanic",
    "fao": "Germanic",
    "isl": "Germanic",
    "nld": "Germanic",
    "nob": "Germanic",
    "swe": "Germanic",
    "cat": "Romance",
    "fra": "Romance",
    "ron": "Romance",
    "spa": "Romance",
    "lat": "Romance",
    "por": "Romance",
    "bul": "Slavic",
    "ces": "Slavic",
    "dsb": "Slavic",
    "hbs": "Slavic",
    "mkd": "Slavic",
    "pol": "Slavic",
    "rus": "Slavic",
    "slv": "Slavic",
    "ukr": "Slavic",
    "lav": "Baltic",
    "lit": "Baltic",
    "gle": "Celtic",
    "hye": "Armenian",
    "kmr": "Iranian",
    "ara": "Semitic",
    "afb": "Semitic",
    "amh": "Semitic",
    "heb": "Semitic",
    "est": "Finnic",
    "fin": "Finnic",
    "olo": "Finnic",
    "vep": "Finnic",
    "hun": "Ugric",
    "sme": "Saami",
    "kat": "Kartvelian",
    "tur": "Turkic",
    "aze": "Turkic",
    "bak": "Turkic",
    "crh": "Turkic",
    "sah": "Turkic",
    "tat": "Turkic",
    "tyv": "Turkic",
    "uzb": "Turkic",
    "ady": "Northwest Caucasian",
    "aym": "Aymaran",
    "azg": "Amuzgoan",
    "czn": "Zapotecan",
    "bod": "Bodic",
    "klr": "Kiranti",
    "cni": "Pre-Andine",
    "dak": "Core Siouan",
    "nav": "Athapaskan",
    "que": "Quechuan",
    "shp": "Panoan",
    "tgl": "Greater Central Philippine",
    "zul": "Bantoid",
}
FAMILY_OF_GENUS = {
    "Semitic": "Afro-Asiatic",
    "Finnic": "Uralic",
    "Ugric": "Uralic",
    "Saami": "Uralic",
    "Kartvelian": "Kartvelian",
    "Turkic": "Turkic",
    "Northwest Caucasian": "Northwest Caucasian",
    "Aymaran": "Aymaran",
    "Amuzgoan": "Otomanguean",
    "Zapotecan": "Otomanguean",
    "Bodic": "Sino-Tibetan",
    "Kiranti": "Sino-Tibetan",
    "Pre-Andine": "Arawakan",
    "Core Siouan": "Siouan",
    "Athapaskan": "Na-Dene",
    "Quechuan": "Quechuan",
    "Panoan": "Panoan",
    "Greater Central Philippine": "Austronesian",
    "Bantoid": "Niger-Congo",
}
NON_IE = set(FAMILY_OF_GENUS)


def family(genus):
    return FAMILY_OF_GENUS.get(genus, "Indo-European")


NEW_UNRELIABLE = {"heb_V", "afb_V", "amh_V", "azg_V", "cni_N", "czn_V", "nav_V", "tgl_V", "zul_N"}
GENERATED = {"aym_N", "aym_V", "que_N", "que_V"}
