\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{iwpctm}[2025/12/15 IWPCTM Extended Abstract]

\LoadClass[11pt]{article}
\RequirePackage{graphicx}
\RequirePackage{newtxtext,newtxmath}
\RequirePackage[
    left=1in,
    right=1in,
    top=0.8in,
    bottom=1.4in
]{geometry}
\RequirePackage[round]{natbib}
\RequirePackage{hyperref}
\RequirePackage{cleveref}
\RequirePackage{amsmath}
\RequirePackage{titlesec}

\titleformat{\section}
  {\normalfont\large\bfseries}
  {\thesection}{1em}{}
\titlespacing*{\section}{0em}{1em}{0em}
\titleformat{\subsection}[runin]
  {\normalfont\normalsize\scshape}
  {\thesubsection}{1em}{}[.]

\date{}
