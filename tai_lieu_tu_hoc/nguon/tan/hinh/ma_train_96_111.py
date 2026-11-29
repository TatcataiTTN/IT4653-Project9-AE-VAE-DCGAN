 96  z = torch.randn(b, z_dim, generator=gen, device=device)
 97  fake = G(z, y)
 98  @\textcolor{black!55}{\itshape \# --- bước D ---}@
 99  d_real = D(x, y)
100  loss_d = bce(d_real, torch.full_like(d_real, cfg["real_label"])) + bce(D(fake.detach(), y), torch.zeros(b, device=device))
     @\textcolor{black!55}{\itshape \# ... dòng 101-103: phạt R1, chỉ chạy ở biến thể r1\_gp}@
104  opt_d.zero_grad(set_to_none=True)
105  loss_d.backward()
106  opt_d.step()
107  @\textcolor{black!55}{\itshape \# --- bước G (không bão hòa): muốn D coi ảnh giả là thật ---}@
108  loss_g = bce(D(fake, y), torch.ones(b, device=device))
109  opt_g.zero_grad(set_to_none=True)
110  loss_g.backward()
111  opt_g.step()
