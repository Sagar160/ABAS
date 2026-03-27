"""Data loading and XML parsing utilities."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pandas as pd


def parse_restaurant_xml(xml_path: str):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    sentence_rows = []
    aspect_rows = []
    category_rows = []

    for sentence in root.findall(".//sentence"):
        sid = sentence.get("id")
        text_node = sentence.find("text")
        text = text_node.text if text_node is not None else ""

        sentence_rows.append({"sentence_id": sid, "text": text})

        aspect_terms = sentence.find("aspectTerms")
        if aspect_terms is not None:
            for at in aspect_terms.findall("aspectTerm"):
                aspect_rows.append(
                    {
                        "sentence_id": sid,
                        "text": text,
                        "aspect_term": at.get("term"),
                        "polarity": at.get("polarity"),
                        "from": int(at.get("from")),
                        "to": int(at.get("to")),
                    }
                )

        aspect_categories = sentence.find("aspectCategories")
        if aspect_categories is not None:
            for ac in aspect_categories.findall("aspectCategory"):
                category_rows.append(
                    {
                        "sentence_id": sid,
                        "text": text,
                        "category": ac.get("category"),
                        "polarity": ac.get("polarity"),
                    }
                )

    sentences_df = pd.DataFrame(sentence_rows).drop_duplicates()
    aspects_df = pd.DataFrame(aspect_rows)
    categories_df = pd.DataFrame(category_rows)
    return sentences_df, aspects_df, categories_df
