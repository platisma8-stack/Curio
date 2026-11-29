"""基于 JSON 文件的轻量级书库、读者分级画像与评分持久化仓库。"""

from __future__ import annotations

import json
from pathlib import Path

from curio.models import Book, Rating, ReaderProfile, RecommendationFilter
from curio.recommender import BookRecommender
from curio.sample_data import (
    create_sample_books,
    create_sample_ratings,
    create_sample_readers,
)
from curio.tagging import BookTagger


class LibraryRepository:
    """负责图书、K-12 读者画像与用户评分数据的加载、多维查询和持久化。"""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._books: dict[str, Book] = {}
        self._readers: dict[str, ReaderProfile] = {}
        self._ratings: dict[tuple[str, str], Rating] = {}

    @classmethod
    def load_or_create_sample(
        cls,
        path: str | Path,
        *,
        persist: bool = True,
    ) -> LibraryRepository:
        """若数据文件已存在则加载；否则用内置 IB K-12 示例馆藏初始化。

        当 persist=True 时会立即写入磁盘；persist=False 时仅在内存中加载示例数据，
        不自动生成 JSON 文件，仅在显式调用 save() 时持久化。
        """
        repo = cls(path)
        if repo.path.exists():
            repo.load()
        else:
            for book in create_sample_books():
                repo.upsert_book(book)
            for reader in create_sample_readers():
                repo.upsert_reader(reader)
            for rating in create_sample_ratings():
                repo.set_rating(rating)
            if persist:
                repo.save()
        return repo

    def load(self) -> None:
        """从 JSON 文件读取书库、读者画像与评分记录。"""
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        self._books = {}
        for item in raw.get("books", []):
            book = Book.from_dict(item)
            self._books[book.id] = book

        self._readers = {}
        for item in raw.get("readers", []):
            reader = ReaderProfile.from_dict(item)
            self._readers[reader.user_id] = reader

        self._ratings = {}
        for item in raw.get("ratings", []):
            rating = Rating.from_dict(item)
            self._ratings[(rating.user_id, rating.book_id)] = rating

    def save(self) -> None:
        """将当前书库、读者画像与评分写回 JSON 文件。"""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "books": [b.to_dict() for b in self.list_books()],
            "readers": [u.to_dict() for u in self.list_readers()],
            "ratings": [r.to_dict() for r in self.list_ratings()],
        }
        self.path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    # --- 图书 CRUD 与多维检索 ---

    def list_books(self) -> list[Book]:
        return sorted(self._books.values(), key=lambda b: b.id)

    def get_book(self, book_id: str) -> Book | None:
        return self._books.get(book_id)

    def upsert_book(self, book: Book) -> Book:
        self._books[book.id] = book
        return book

    def next_book_id(self) -> str:
        """生成下一个自增图书 ID，如 b25。"""
        max_num = 0
        for book_id in self._books:
            if book_id.startswith("b") and book_id[1:].isdigit():
                max_num = max(max_num, int(book_id[1:]))
        return f"b{max_num + 1:02d}"

    def find_by_tag(self, tag: str) -> list[Book]:
        """按单个标签（支持中英别名与六维结构化标签）检索图书。"""
        tagger = BookTagger()
        target = tagger.normalize_tag(tag).lower()
        results: list[Book] = []
        for book in self.list_books():
            all_norm = {
                tagger.normalize_tag(t).lower()
                for t in book.all_tags(include_metadata_badges=True)
            }
            if target in all_norm:
                results.append(book)
        return results

    def filter_books(
        self,
        filters: RecommendationFilter | None = None,
        tag: str | None = None,
    ) -> list[Book]:
        """按多维 IB 课程、适读年级、蓝思区间与标签条件联合过滤图书。"""
        candidates = self.find_by_tag(tag) if tag else self.list_books()
        if filters is None:
            return candidates
        guard = BookRecommender(self.list_books(), self.list_ratings(), self.list_readers())
        return [b for b in candidates if guard.passes_guardrails(b, filters=filters)]

    # --- 读者画像 CRUD ---

    def list_readers(self) -> list[ReaderProfile]:
        return sorted(self._readers.values(), key=lambda r: r.user_id)

    def get_reader(self, user_id: str) -> ReaderProfile | None:
        return self._readers.get(user_id)

    def upsert_reader(self, reader: ReaderProfile) -> ReaderProfile:
        self._readers[reader.user_id] = reader
        return reader

    # --- 评分 CRUD ---

    def list_ratings(self) -> list[Rating]:
        return sorted(
            self._ratings.values(), key=lambda r: (r.user_id, r.book_id)
        )

    def get_user_ratings(self, user_id: str) -> list[Rating]:
        return [r for r in self.list_ratings() if r.user_id == user_id]

    def set_rating(self, rating: Rating) -> Rating:
        if rating.book_id not in self._books:
            raise KeyError(f"书籍不存在: {rating.book_id}")
        self._ratings[(rating.user_id, rating.book_id)] = rating
        return rating

    def list_users(self) -> list[str]:
        rated_users = {r.user_id for r in self._ratings.values()}
        profile_users = set(self._readers.keys())
        return sorted(rated_users | profile_users)
