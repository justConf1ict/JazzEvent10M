"""Recover the typed first-pass events before optional arrangement."""

from dataclasses import fields

from .format import Event


def events_from(doc):
    names = {f.name for f in fields(Event)}
    return [Event(**{k: v for k, v in item.items() if k in names}) for item in doc["events"]]
