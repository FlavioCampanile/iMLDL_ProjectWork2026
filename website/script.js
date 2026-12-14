// Places each margin note next to the phrase it explains (wide screens only).
// Without this script the notes simply stack in order, which is still readable.
(function () {
  var marks = document.querySelectorAll(".review .mark");
  var list = document.querySelector(".review .notes");
  if (!list || marks.length === 0) return;
  var notes = list.querySelectorAll(".note");
  var wide = window.matchMedia("(min-width: 761px)");

  function place() {
    if (!wide.matches) {
      list.classList.remove("is-placed");
      list.style.height = "";
      notes.forEach(function (n) { n.style.top = ""; });
      return;
    }
    list.classList.add("is-placed");
    var origin = list.getBoundingClientRect().top;
    var bottom = 0;
    notes.forEach(function (note, i) {
      var mark = marks[i];
      if (!mark) return;
      // First line of the marked phrase
      var line = mark.getClientRects()[0] || mark.getBoundingClientRect();
      var top = line.top - origin + (line.height - note.offsetHeight) / 2;
      top = Math.max(top, bottom + 6);
      note.style.top = top + "px";
      bottom = top + note.offsetHeight;
    });
    list.style.height = bottom + "px";
  }

  place();
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(place);
  window.addEventListener("resize", place);
})();
